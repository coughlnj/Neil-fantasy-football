"""The field check (ffsim/fieldcheck.py): a contest's real field on its slate, measured alike
with the simulated fields. These use a made-up slate; the real contests aren't committed."""
import json

import numpy as np
import pandas as pd
import pytest

from ffsim import fieldcheck as F
from ffsim.contest import Contest, generated_payouts
from ffsim.cli import main
from ffsim.field import sample_field_by_group, shaken_ownership, target_ownership
from ffsim.sample import sample_slate
from ffsim.settings import load_settings

# A field built quickly: the check's mechanics are tested here, not the field's fit.
QUICK = {"calibration_rounds": 2, "calibration_lineups": 1500, "ownership_scenarios": 2}
DIGITS = str.maketrans("0123456789", "abcdefghij")


@pytest.fixture(scope="module")
def settings():
    base = load_settings()
    return {**base, "field": {**base["field"], **QUICK}}


@pytest.fixture(scope="module")
def slate():
    # Names of letters only, as real ones are: names are matched with their digits taken out.
    players = sample_slate(games=6, seed=3)
    players["name"] = players["name"].str.translate(DIGITS)
    players["game"] = [" v ".join(sorted(p)) for p in zip(players["team"], players["opponent"])]
    return players


def _slots(lineup: np.ndarray, players: pd.DataFrame, hidden: tuple = (), unstarted: frozenset = frozenset()) -> str:
    """A lineup as a standings export writes it: DST, FLEX, QB, RB, RB, TE, WR, WR, WR. Players of
    the `hidden` positions, and the `unstarted` players, read LOCKED, as before their games start."""
    by = {p: ["LOCKED" if p in hidden or i in unstarted else players.loc[i, "name"] for i in lineup
              if players.loc[i, "position"] == p] for p in ("QB", "RB", "WR", "TE", "DST")}
    flex = next(by[p].pop() for p, n in (("RB", 2), ("WR", 3), ("TE", 1)) if len(by[p]) > n)
    return (f"DST {by['DST'][0]}  FLEX {flex} QB {by['QB'][0]} RB {by['RB'][0]} RB {by['RB'][1]} TE {by['TE'][0]} "
            f"WR {by['WR'][0]} WR {by['WR'][1]} WR {by['WR'][2]}")


def write_standings(path, lineups: np.ndarray, players: pd.DataFrame, users: list, points: np.ndarray,
                    hidden: tuple = (), unstarted: frozenset = frozenset()) -> None:
    """A DraftKings standings export of `lineups` entered by `users`, with the players' real
    ownership and points listed beside them; every third lineup's `hidden` positions read LOCKED.
    The `unstarted` players' games hadn't started: they read LOCKED everywhere and aren't listed."""
    count = pd.Series(users).value_counts()
    seen: dict = {}
    rows = []
    for k, (lineup, user) in enumerate(zip(lineups, users)):
        seen[user] = seen.get(user, 0) + 1
        name = f"{user} ({seen[user]}/{count[user]})" if count[user] > 1 else user
        text = _slots(lineup, players, hidden if k % 3 == 0 else (), unstarted)
        total = float(points[lineup].sum())
        rows.append([str(k + 1), str(1000 + k), name, "0", f"{total:.2f}", text])
    used = [i for i in np.unique(lineups) if i not in unstarted]
    own = 100 * np.bincount(lineups.ravel(), minlength=len(players)) / len(lineups)
    listed = [[players.loc[i, "name"], players.loc[i, "position"], f"{own[i]:.2f}%", f"{points[i]:.1f}"] for i in used]
    width = max(len(rows), len(listed))
    lines = ["Rank,EntryId,EntryName,TimeRemaining,Points,Lineup,,Player,Roster Position,%Drafted,FPTS"]
    for k in range(width):
        left = rows[k] if k < len(rows) else [""] * 6
        right = listed[k] if k < len(listed) else [""] * 4
        lines.append(",".join(left + [""] + right))
    path.write_text("\n".join(lines) + "\n")


def write_entries_export(path, players: pd.DataFrame, contest: str, entry_ids: list) -> None:
    """A DraftKings entries export: the user's entries in a contest, and the slate's player pool."""
    head = ["Entry ID", "Contest Name", "Contest ID", "Entry Fee", "QB", "RB", "RB", "WR", "WR", "WR", "TE", "FLEX",
            "DST", "", "Instructions"]
    pool = [["Position", "Name + ID", "Name", "ID", "Roster Position", "Salary", "Game Info", "TeamAbbrev",
             "AvgPointsPerGame"]]
    for i, p in players.iterrows():
        game = f"{p['team']}@{p['opponent']} 11/08/2026 01:00PM ET"
        pool.append([p["position"], f"{p['name']} ({500 + i})", p["name"], str(500 + i), p["position"],
                     str(int(p["salary"])), game, p["team"], "10"])
    entries = [[str(e), "Flea Flicker", contest, "$5"] + [""] * 10 for e in entry_ids]
    lines = [",".join(head)]
    for k in range(max(len(entries) + 1, len(pool) + 1)):
        left = entries[k] if k < len(entries) else [""] * 14
        right = pool[k - 1] if 1 <= k <= len(pool) else []
        lines.append(",".join(left + right))
    path.write_text("\n".join(lines) + "\n")


def users_for(kinds: np.ndarray) -> list:
    """Entrants for lineups of the given kinds: one entry each, a few, many, or 150 (a last
    entrant too small for their kind takes the one before's lineups too)."""
    sizes = {"1 entry": (1, 1), "2-19": (5, 2), "20-149": (40, 20), "150": (150, 150)}
    users = [None] * len(kinds)
    for kind, (size, least) in sizes.items():
        rows = np.flatnonzero(kinds == kind)
        chunks = [rows[s: s + size] for s in range(0, len(rows), size)]
        if len(chunks) > 1 and len(chunks[-1]) < least:
            chunks[-2:] = [np.concatenate(chunks[-2:])]
        for number, chunk in enumerate(chunks):
            for r in chunk:
                users[r] = f"{kind.replace(' ', '').replace('-', 'to')}user{number}".translate(DIGITS)
    return users


@pytest.fixture(scope="module")
def contest_files(tmp_path_factory, slate, settings):
    """A made-up week: a 'real' field drawn by the field builder itself, entered by entrants of
    its own kinds, a player the projections leave out, and the user's two entries."""
    folder = tmp_path_factory.mktemp("week")
    lineups, _, groups = sample_field_by_group(slate, settings, 1500, seed=11)
    kinds = F.group_kinds(groups, settings)
    rng = np.random.default_rng(5)
    points = np.maximum(slate["mean"].to_numpy() * rng.lognormal(0, 0.5, len(slate)), 0)
    users = users_for(kinds)
    for path in ("2026-11-08_198000900.csv", "2026-11-15_198000901.csv"):
        write_standings(folder / path, lineups, slate, users, points, hidden=() if "11-08" in path else ("RB",))
    # Downloaded while the last game was still to start.
    late_game = sorted(slate["game"].unique())[-1]
    write_standings(folder / "2026-11-08_198000902.csv", lineups, slate, users, points,
                    unstarted=frozenset(np.flatnonzero(slate["game"] == late_game)))
    # The projections at lock: an early version, and the last one, which leaves a player out.
    left_out = int(np.bincount(lineups.ravel(), minlength=len(slate))[slate["position"] == "WR"].argmax())
    left_out = int(np.flatnonzero(slate["position"] == "WR")[left_out])
    projections = folder / "projections"
    projections.mkdir()
    slate.drop(columns="game").to_csv(projections / "2026-11-08_v1.csv", index=False)
    slate.drop(index=left_out).drop(columns="game").to_csv(projections / "2026-11-08_v2.csv", index=False)
    exports = folder / "dkentries"
    exports.mkdir()
    write_entries_export(exports / "DKEntries_a.csv", slate, "198000777", [1003])
    write_entries_export(exports / "DKEntries_b.csv", slate, "198000900", [1000, 1001])
    return {"folder": folder, "lineups": lineups, "kinds": kinds, "users": users, "points": points,
            "left_out": slate.loc[left_out, "name"], "late_game": late_game}


def test_a_week_reads_onto_its_slate(contest_files, slate):
    folder = contest_files["folder"]
    standings = str(folder / "2026-11-08_198000900.csv")
    projections, export = F.week_files(standings, str(folder / "projections"), str(folder / "dkentries"))
    assert projections.endswith("2026-11-08_v2.csv") and export.endswith("DKEntries_b.csv")
    assert F.contest_id(standings) == "198000900"
    week = F.load_week(standings, projections, export)
    names = week.players["name"].to_numpy()
    # Every real lineup comes back with its own players, the left-out player among them.
    back = {tuple(sorted(names[row])) for row in week.real}
    made = {tuple(sorted(slate["name"].to_numpy()[row])) for row in contest_files["lineups"]}
    assert back == made
    extra = week.players[~week.players["on_slate"]]
    assert extra["name"].tolist() == [contest_files["left_out"]]
    who = slate.set_index("name").loc[contest_files["left_out"]]
    assert extra.iloc[0][["team", "opponent", "salary"]].tolist() == [who["team"], who["opponent"], who["salary"]]
    assert week.slate["name"].tolist() == names[week.players["on_slate"].to_numpy()].tolist()
    # The entrants' kinds come back as the field drew them, and the user's two entries are marked.
    assert (week.entries["kind"].to_numpy() == contest_files["kinds"]).all()
    assert week.entries.loc[week.entries["mine"], "entry_id"].tolist() == ["1000", "1001"]
    # Real ownership and points are each player's in the standings.
    own = 100 * np.bincount(contest_files["lineups"].ravel(), minlength=len(slate)) / 1500
    on = week.players[week.players["on_slate"]].set_index("name")
    assert np.allclose(on["real_own"], pd.Series(own, index=slate["name"]).loc[on.index], atol=0.006)
    # Standings downloaded while games were still to start hide players: refused.
    with pytest.raises(ValueError, match="LOCKED"):
        F.load_week(str(folder / "2026-11-15_198000901.csv"), projections, None)


def test_build_report_measures_a_simulated_field_as_the_real_one(contest_files, settings):
    """The real lineups measured again as a simulated field: the same quality, distances from the
    best lineup and leans; copies counted by lineup there, by entrant in the real field; and the
    lineups holding the player the projections leave out set apart as the weakest."""
    folder = contest_files["folder"]
    week = F.load_week(str(folder / "2026-11-08_198000900.csv"), str(folder / "projections" / "2026-11-08_v2.csv"),
                       F.entries_export(str(folder / "dkentries"), "198000900"))
    report = F.build_report(week, {"again": (week.real, week.entries["kind"].to_numpy())}, settings)
    table = F.lineup_table(week.real, week.players)
    assert report["best"] >= np.nanmax(table["projection"]) - 1e-6      # no lineup projects above the best
    quality, bands = report["quality"], report["bands"]
    for kind in ("all",) + F.KINDS:
        assert np.allclose(quality[(kind, "real")], quality[(kind, "again")], equal_nan=True)
    assert np.allclose(bands[("real", "lineups (%)")], bands[("again", "lineups (%)")])
    assert bands[("real", "lineups (%)")].sum() == pytest.approx(100)
    pd.testing.assert_frame_equal(report["leans"]["real"], report["leans"]["again"])
    assert set(report["leans"]["real"].index) == set(F.KINDS)
    copies = report["copies"]
    held = pd.DataFrame({"key": [tuple(r) for r in week.real], "user": week.entries["user"].to_numpy()})
    twice = 100 * held.duplicated(keep=False).mean()
    assert copies.loc["Entered more than once by one entrant (%)", ("all", "real")] == pytest.approx(twice)
    another = "Another entrant holds it too (%)"
    assert copies.loc[another, ("all", "real")] <= copies.loc[another, ("all", "again")] + 1e-9
    off = (week.real >= len(week.slate)).any(axis=1)
    weakest = report["weakest"]["all"]
    assert 0 < off.mean() < 1
    assert weakest["Holds a player the projections leave out (%)"] == pytest.approx(100 * off.mean())
    made = week.entries["entry_id"].astype(int).to_numpy() - 1000         # each entry's made-up lineup
    real_points = contest_files["points"][contest_files["lineups"][made]].sum(axis=1)
    assert weakest["Their real points"] == pytest.approx(real_points[off].mean(), abs=0.5)


def test_entrant_sets_measure_each_entrants_lineups_together():
    """Two entrants of a few entries (one entering a lineup twice) and one of 150 whose lineups
    share players in pairs but no trio; a single entry, measured with neither."""
    players = pd.DataFrame({"position": ["QB", "QB"] + ["WR"] * 21})
    x1 = [0, 2, 3, 5, 6, 7, 8, 9, 10]
    x3 = [1, 2, 4, 5, 6, 8, 9, 10, 11]                  # shares 6 with x1
    y1, y2 = [0, 2, 3, 4, 5, 6, 7, 9, 10], [0, 3, 4, 5, 7, 8, 9, 10, 11]      # share 7
    z1, z2, z3 = [0, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 10, 11, 12, 13, 14, 15, 16], [0, 2, 10, 17, 18, 19, 20, 21, 22]
    rows = [(x1, 7, "2-19"), (z1, 3, "150"), (y1, 4, "2-19"), (x1, 7, "2-19"), (z2, 3, "150"), (x3, 7, "2-19"),
            (y2, 4, "2-19"), (z3, 3, "150"), (y2, 9, "1 entry")]
    lineups = np.array([r[0] for r in rows])[:, ::-1]
    owner, kinds = np.array([r[1] for r in rows]), np.array([r[2] for r in rows], dtype=object)
    t = F.entrant_sets(lineups, owner, kinds, players)
    assert list(t.columns) == ["2-19", "150"]
    few, many = t["2-19"], t["150"]
    assert few["Entrants"] == 2 and few["Lineups"] == 5
    assert few["A lineup it had entered already (% of lineups)"] == pytest.approx(20)
    assert few["Players per lineup"] == pytest.approx((12 / 3 + 11 / 2) / 2)
    assert few["Quarterbacks"] == pytest.approx(1.5)
    assert few["Most-used quarterback (% of its lineups)"] == pytest.approx(100 * (2 / 3 + 1) / 2)
    for core in ("player", "pair of players", "trio of players"):
        assert few[f"Most-used {core} (% of its lineups)"] == pytest.approx(100)
    assert few["Players two of its lineups share"] == pytest.approx(((9 + 6 + 6) / 3 + 7) / 2)
    assert few["Two of its lineups sharing 5 or more (%)"] == pytest.approx(100)
    assert few["Two of its lineups sharing 7 or more (%)"] == pytest.approx(100 * (1 / 3 + 1) / 2)
    assert few["Two of its lineups with one quarterback (%)"] == pytest.approx(100 * (1 / 3 + 1) / 2)
    assert many["Entrants"] == 1 and many["A lineup it had entered already (% of lineups)"] == 0
    assert many["Players per lineup"] == pytest.approx(23 / 3)
    assert many["Most-used player (% of its lineups)"] == pytest.approx(100)
    assert many["Most-used pair of players (% of its lineups)"] == pytest.approx(200 / 3)
    assert many["Most-used trio of players (% of its lineups)"] == pytest.approx(100 / 3)
    assert many["Players two of its lineups share"] == pytest.approx(5 / 3)
    assert many["Two of its lineups sharing 5 or more (%)"] == 0
    assert many["Two of its lineups with one quarterback (%)"] == pytest.approx(100 / 3)


def test_lineups_are_dealt_into_entrants_of_the_given_sizes():
    kinds = np.array(["2-19"] * 10 + ["150"] * 300 + ["1 entry"] * 5 + ["20-149"] * 7, dtype=object)
    owner = F.deal_entrants(kinds, {"2-19": [2, 3], "150": [150], "20-149": [5]}, np.random.default_rng(4))
    held = pd.DataFrame({"owner": owner, "kind": kinds})
    assert (held.groupby("owner")["kind"].nunique() == 1).all()
    sizes = held.groupby(["kind", "owner"]).size()
    assert sorted(sizes["2-19"]) == [2, 2, 3, 3]
    assert sorted(sizes["150"]) == [150, 150]
    assert sorted(sizes["20-149"]) == [2, 5]                       # the last entrant cut short
    assert sorted(sizes["1 entry"]) == [1] * 5


def test_an_independent_fields_entrants_are_like_lineups_dealt_at_random(contest_files):
    """The made-up week's entrants hold chunks of a field the builder drew lineup by lineup: their
    sets look like the same lineups dealt at random, as do the field's own lineups dealt again."""
    folder = contest_files["folder"]
    week = F.load_week(str(folder / "2026-11-08_198000900.csv"), str(folder / "projections" / "2026-11-08_v2.csv"),
                       F.entries_export(str(folder / "dkentries"), "198000900"))
    kinds = week.entries["kind"].to_numpy()
    report = F.entrant_report(week, {"again": (week.real, kinds)}, seed=3)
    users = pd.Series(contest_files["users"])
    for kind in F.SET_KINDS:
        table = report[kind]
        assert list(table.columns) == ["real", "dealt at random", "again"]
        assert (table.loc[["Entrants", "Lineups"]].nunique(axis=1) == 1).all()
        assert table.loc["Entrants", "real"] == users[contest_files["kinds"] == kind].nunique()
        shared = table.loc["Players two of its lineups share"]
        assert abs(shared["real"] - shared["dealt at random"]) < 0.2 and abs(shared["again"] - shared["real"]) < 0.2
        assert table.loc["A lineup it had entered already (% of lineups)"].max() < 1


def test_lineup_table_measures_how_a_lineup_is_built():
    players = pd.DataFrame({
        "name": list("abcdefghijk"),
        "position": ["QB", "WR", "WR", "TE", "WR", "RB", "RB", "WR", "DST", "RB", "TE"],
        "team": ["X", "X", "X", "X", "Y", "X", "Z", "W", "Y", "Y", "Z"],
        "opponent": ["Y", "Y", "Y", "Y", "X", "Y", "W", "Z", "X", "X", "W"],
        "salary": [8000, 7000, 6000, 5000, 5000, 6000, 5000, 4000, 3000, 4000, 3000],
        "mean": [20.0, 15, 14, 10, 12, 14, 12, 9, 7, 11, 6],
        "ownership": [10.0, 20, 10, 5, 8, 30, 12, 3, 9, 4, 1],
        "real_own": [12.0, 18, 9, 6, 9, 35, 10, 2, 10, 5, 1],
        "points": [25.0, 20, 3, 8, 15, 12, 9, 4, 10, 6, 2],
        "on_slate": [True] * 10 + [False],
    })
    stack = [0, 1, 2, 3, 4, 5, 6, 7, 8]          # QB with 3 of his pass catchers and an opposing one
    plain = [0, 5, 9, 1, 4, 7, 3, 10, 8]          # a TE flex (one left off the slate), the defense's own back
    table = F.lineup_table(np.array([stack, plain, stack]), players)
    # Running backs with their own pass catchers, and a second game (Z against W) built around.
    assert table["rb_catchers"].tolist() == [3, 3, 3]
    assert table["max_other_game"].tolist() == [2, 2, 2] and table["other_facing"].tolist() == [1, 1, 1]
    assert not table["dst_with_qb"].any()
    own_dst = pd.concat([players, pd.DataFrame({"name": ["l"], "position": ["DST"], "team": ["X"], "opponent": ["Y"],
                                                "salary": [2500], "mean": [6.0], "ownership": [5.0], "real_own": [4.0],
                                                "points": [3.0], "on_slate": [True]})], ignore_index=True)
    assert F.lineup_table(np.array([plain[:-1] + [11]]), own_dst)["dst_with_qb"].tolist() == [True]
    first = table.iloc[0]
    assert (first["qb_mates"], first["qb_foes"], first["max_team"], first["max_game"]) == (3, 1, 5, 6)
    assert first["rb_with_qb"] and not first["rb_vs_qb"] and first["flex"] == "WR" and first["n_games"] == 2
    assert first["dst_vs_qb"] and first["facing_dst"] and not first["rb_with_dst"]
    assert first["salary_left"] == 50000 - 49000 and first["projection"] == pytest.approx(113)
    assert first["copies"] == 2 and table.iloc[1]["copies"] == 1
    second = table.iloc[1]
    assert (second["qb_mates"], second["qb_foes"], second["flex"], second["off_slate"]) == (2, 1, "TE", 1)
    assert second["rb_with_dst"] and second["rb_vs_qb"] and second["n_games"] == 2
    assert second["own_proj"] == pytest.approx(np.log([10, 30, 4, 20, 8, 3, 5, 1, 9]).sum())
    summary = F.construction(table)
    assert summary.loc["QB with 3 or more (%)", "all"] == pytest.approx(200 / 3)
    assert summary.loc["Shares its lineup with another entry (%)", "all"] == pytest.approx(200 / 3)


def test_pair_lifts_count_each_relationship(contest_files, slate):
    """Each pair of players by how they sit in a lineup, and how much more often each kind of pair
    shares a lineup than ownership alone would give, counted here lineup by lineup."""
    pairs = F.pair_types(slate)
    pos, team, opp = (slate[c].to_numpy() for c in ("position", "team", "opponent"))
    kind = {(min(i, j), max(i, j)): t for i, j, t in zip(pairs["i"], pairs["j"], pairs["type"])}
    qb, wr, dst = (np.flatnonzero(pos == p) for p in ("QB", "WR", "DST"))
    mate = next(w for w in wr if team[w] == team[qb[0]])
    facing = next(d for d in dst if opp[d] == team[qb[0]])
    other_qb = next(q for q in qb if team[q] != team[qb[0]])
    assert kind[tuple(sorted((qb[0], mate)))] == "QB + own pass catcher"
    assert kind[tuple(sorted((qb[0], facing)))] == "QB facing the defense"
    assert tuple(sorted((qb[0], other_qb))) not in kind and tuple(sorted(dst[:2])) not in kind   # never together
    assert len(pairs) == len(set(kind))
    lineups = contest_files["lineups"][:400]
    lifts = F.pair_lifts(lineups, slate, pairs)
    own = np.bincount(lineups.ravel(), minlength=len(slate)) / len(lineups)
    game = np.array([" v ".join(sorted(p)) for p in zip(team, opp)])
    q_game = game[lineups[np.arange(len(lineups)), (pos[lineups] == "QB").argmax(axis=1)]]
    elsewhere = {g: np.mean(q_game != g) for g in set(game)}
    for relation in ("QB + own pass catcher", "RB + opposing pass catcher", "two pass catchers, one team"):
        both = sum(kind.get((a, b)) == relation for row in lineups for a in row for b in row if a < b)
        alone = sum(own[a] * own[b] for (a, b), t in kind.items() if t == relation)
        assert lifts.loc[relation, "lift"] == pytest.approx(both / len(lineups) / alone)
        away = sum(kind.get((a, b)) == relation and game[a] != q for row, q in zip(lineups, q_game)
                   for a in row for b in row if a < b)
        alone = sum(own[a] * own[b] * elsewhere[game[a]] for (a, b), t in kind.items() if t == relation)
        if relation in F.AWAY:
            assert lifts.loc[relation + ", another game", "lift"] == pytest.approx(away / len(lineups) / alone)
    assert lifts.loc["QB + own pass catcher", "lift"] > 2        # stacks
    assert lifts.loc["QB facing the defense", "lift"] < 0.5


def test_pair_report_finds_the_same_builder_alike(slate, settings):
    """Two fields the builder drew, one as the real field: their pairs, kind by kind and pair by
    pair, their quarterbacks' stack shapes and their games agree within the draw's noise. Each
    field draws its own taste (the groups' random_lean), which moves pairs, stacks and games from
    field to field by more than that, so these two are drawn without it."""
    plain = {**settings, "field": {**settings["field"],
                                   "groups": [{**g, "random_lean": 0.0} for g in settings["field"]["groups"]]}}
    fields = [sample_field_by_group(slate, plain, 6000, seed=s) for s in (21, 22)]
    players = slate.assign(real_own=100 * fields[0][1], points=slate["mean"], on_slate=True)
    entries = pd.DataFrame({"kind": F.group_kinds(fields[0][2], plain)})
    week = F.Week("made up", players, fields[0][0], entries)
    out = F.pair_report(week, {"same builder": (fields[1][0], F.group_kinds(fields[1][2], plain))})
    types = out["types"]
    common = types[types["real pairs per lineup"] >= 0.1]
    assert len(common) >= 10 and (np.log(common["same builder"] / common["real"]).abs() < 0.1).all()
    big = out["by_kind"].xs("150", axis=1, level=0).loc[common.index]
    assert (np.log(big["same builder"] / big["real"]).abs() < 0.2).all()
    assert out["pairs"]["same builder"] > 0.7
    assert (out["over"]["gap"] >= 0).all() and (out["under"]["gap"] <= 0).all()
    qb = out["qb"]
    assert (qb["share real"] >= 1).all() and (qb["share real"] - qb["share same builder"]).abs().max() < 3
    games = out["games"]
    assert (games["real"] - games["same builder"]).abs().max() < 3


def test_payout_lines_are_the_fields_order_statistics():
    rng = np.random.default_rng(2)
    scores = rng.normal(10, 3, size=(40, 30)).astype(np.float32)
    field = np.sort(rng.choice(40, size=(2000, 9)), axis=1)
    contest = Contest("t", 5, 2001, generated_payouts(5, 2001))
    lines = F.payout_lines(field, scores, contest, chunk=7)
    totals = scores[field].sum(axis=1)
    ordered = -np.sort(-totals, axis=0)
    assert np.allclose(lines["first"], ordered[0])
    assert np.allclose(lines["top 0.1%"], ordered[1])
    assert np.allclose(lines["top 1%"], ordered[19])
    assert np.allclose(lines["cash line"], ordered[round(len(contest.payouts) / 2001 * 2000) - 1])
    same = F.compare_lines(lines, {"copy": lines})
    assert (same["gap"] == 0).all() and np.allclose(same["correlation"], 1)


def test_a_field_the_builder_drew_itself_cannot_be_told_apart(contest_files, slate, settings, tmp_path):
    folder = contest_files["folder"]
    standings = str(folder / "2026-11-08_198000900.csv")
    week = F.load_week(standings, str(folder / "projections" / "2026-11-08_v1.csv"),
                       F.entries_export(str(folder / "dkentries"), "198000900"))
    contest = Contest("t", 5, 1501, generated_payouts(5, 1501))
    out = F.check_week(week, settings, contest, sims=300, sample=40, seed=1, cache_dir=str(tmp_path),
                       classify_rows=1500, log=lambda m: None)
    # The same builder on the same ownership: no lineup feature tells them apart.
    shape = out["classify"]["projected"]["shape"]
    assert 0.42 < shape["auc"] < 0.58
    assert (out["classify"]["projected"]["features"] - 0.5).abs().max() < 0.06
    overall = out["overall"]
    assert abs(overall.loc["QB with no pass catcher (%)", "real"] - overall.loc["QB with no pass catcher (%)",
                                                                                "projected"]) < 5
    # It puts players together as the real field does: kind by kind, pair by pair, quarterback by quarterback.
    types = out["pairs"]["types"]
    common = types[types["real pairs per lineup"] >= 0.3]
    assert len(common) >= 6 and (np.log(common["projected"] / common["real"]).abs() < 0.15).all()
    qb = out["pairs"]["qb"]
    assert len(qb) >= 5 and (qb["alone real"] - qb["alone real ownership"]).abs().mean() < 12
    games = out["pairs"]["games"]
    assert (games.filter(like="most from one game", axis=0).sum() - 100).abs().max() < 1e-6
    # Its payout lines follow the real field's slate by slate.
    lines = out["lines"].xs("projected", level=0)
    assert (lines["correlation"] > 0.85).all() and lines.loc["cash line", "correlation"] > 0.98
    assert abs(lines.loc["cash line", "gap"]) < 1.5 and abs(lines.loc["top 1%", "gap"]) < 2
    # Every lineup is graded against every field, and the real copies are counted.
    grades = out["grades"]
    assert {"your entries", "real, 150", "all real"} <= set(grades.index)
    assert grades.loc["your entries", "lineups"] == 2
    for col in ("ROI real field", "ROI weekly grading", "ROI projected", "ROI real ownership"):
        assert np.isfinite(grades[col]).all()
    assert (out["graded"]["real_copies"] >= out["graded"]["own_copies"]).all()
    assert (out["graded"]["own_copies"] >= 0).all()
    assert "real copies, the entrant's own" in grades.columns
    # Each entrant's lineups as a set, the real field's beside the simulated fields dealt into its entrants.
    entrants = out["entrants"]
    assert set(entrants.columns.get_level_values(0)) <= set(F.SET_KINDS)
    assert {"real", "dealt at random", "projected", "real ownership"} == set(entrants.columns.get_level_values(1))
    # Graded on the same slates, the real lineups rank alike against either field.
    assert grades.loc["all real", "rank corr weekly grading"] > 0.7


def test_standings_from_before_the_last_game_give_the_started_games_ownership(contest_files, slate, settings):
    folder = contest_files["folder"]
    path = str(folder / "2026-11-08_198000902.csv")
    projections = str(folder / "projections" / "2026-11-08_v1.csv")
    with pytest.raises(ValueError, match="ownership-only"):
        F.load_week(path, projections)
    week = F.load_week(path, projections, partial=True)
    on = week.players[week.players["on_slate"]]
    late = (on["game"] == contest_files["late_game"]).to_numpy()
    assert late.any() and on.loc[late, "real_own"].isna().all() and on.loc[~late, "real_own"].notna().all()
    own = 100 * np.bincount(contest_files["lineups"].ravel(), minlength=len(slate)) / 1500
    expect = pd.Series(own, index=slate["name"]).loc[on.loc[~late, "name"]]
    assert np.allclose(on.loc[~late, "real_own"], expect, atol=0.006)
    assert week.real.shape == (0, 9) and "LOCKED" not in week.players["name"].tolist()
    assert len(F.ownership_table(week, settings)) == (~late).sum()


def test_shaken_ownership_splits_each_game_between_its_sides(slate, settings):
    own = slate["ownership"].to_numpy(float)
    pos = slate["position"].to_numpy()
    # Without a split, the misses are drawn as before: one per player, sized by projected ownership.
    rng, again = np.random.default_rng(9), np.random.default_rng(9)
    error = settings["field"]["ownership_error"]
    plain = {**settings, "field": {**settings["field"], "ownership_error": {k: error[k] for k in ("at_pct", "log_sd")}}}
    out = shaken_ownership(slate, plain, rng)
    sd = np.interp(np.log(np.clip(own, error["at_pct"][0], error["at_pct"][-1])), np.log(error["at_pct"]),
                   error["log_sd"])
    expect = own * np.exp(sd * again.standard_normal(len(own)))
    for p in np.unique(pos):
        expect[pos == p] *= own[pos == p].sum() / expect[pos == p].sum()
    assert np.allclose(out, np.minimum(expect, 100.0))
    # With only the split: one side's quarterbacks, pass catchers and defense move up by the game's
    # draw and the other side's down by as much; running backs don't move; totals are kept. (Halved,
    # no player's ownership reaches the 100% it is held to.)
    only_split = {"at_pct": [1.0, 30.0], "log_sd": [1e-9, 1e-9], "game_split_sd": 0.3,
                  "split_positions": ["QB", "WR", "TE", "DST"]}
    split = {**settings, "field": {**settings["field"], "ownership_error": only_split}}
    slate = slate.assign(ownership=slate["ownership"] / 2)
    own = own / 2
    rng = np.random.default_rng(4)
    teams = sorted(slate["team"].unique())
    first = {t: slate.loc[(slate["team"] == t) & (pos == "QB") & (own > 0)].index[0] for t in teams}
    wr = {t: slate.loc[(slate["team"] == t) & (pos == "WR") & (own > 0)].index[0] for t in teams}
    rb = {t: slate.loc[(slate["team"] == t) & (pos == "RB") & (own > 0)].index[0] for t in teams}
    pairs = sorted({tuple(sorted(g)) for g in zip(slate["team"], slate["opponent"])})
    gaps = []
    for _ in range(300):
        out = shaken_ownership(slate, split, rng)
        for p in np.unique(pos):
            assert out[pos == p].sum() == pytest.approx(own[pos == p].sum())
        shift = np.log(np.where(own > 0, out, 1.0) / np.where(own > 0, own, 1.0))
        for a, b in pairs:
            qb = shift[first[a]] - shift[first[b]]
            assert shift[wr[a]] - shift[wr[b]] == pytest.approx(qb, abs=1e-6)
            assert shift[rb[a]] - shift[rb[b]] == pytest.approx(0.0, abs=1e-6)
            gaps.append(qb / 2)
    assert np.std(gaps) == pytest.approx(0.3, rel=0.1)


def test_the_fit_finds_the_misses_it_was_given():
    rng = np.random.default_rng(8)

    def own_sd(p):
        return np.exp(np.log(0.35) - 0.25 * (np.log(p) - np.log(5.0)))

    def weeks(split):
        rows = []
        for week in range(8):
            for g in range(14):
                a, b = f"W{week}G{g}A", f"W{week}G{g}B"
                draw = split * rng.standard_normal()
                for team, opp, sign in ((a, b, 1.0), (b, a, -1.0)):
                    for position, count in (("QB", 2), ("RB", 3), ("WR", 5), ("TE", 2), ("DST", 1)):
                        for _ in range(count):
                            p = float(np.exp(rng.uniform(np.log(0.6), np.log(30.0))))
                            miss = own_sd(p) * rng.standard_normal() + (0.0 if position == "RB" else sign * draw)
                            rows.append({"week": f"w{week}", "team": team, "opponent": opp, "game": f"{a} v {b}",
                                         "position": position, "projected": p, "miss": miss})
        return [pd.DataFrame(rows)]

    fit = F.fit_ownership_error(weeks(0.2))
    for at, sd in zip(fit["at_pct"], fit["log_sd"]):
        assert sd == pytest.approx(own_sd(at), rel=0.1)
    assert fit["game_split_sd"] == pytest.approx(0.2, abs=0.04)
    assert abs(fit["lean"]) < 0.03 and fit["log-likelihood"] - fit["without the split"] > 10
    assert F.fit_ownership_error(weeks(0.0))["game_split_sd"] < 0.06


def test_a_shaken_version_as_the_real_ownership_sits_among_the_versions(slate, settings):
    # Real ownership that is one more shaken version: where it sits among the versions is even.
    rng = np.random.default_rng(12)
    crowding, levels = [], []
    for k in range(12):
        version = 100 * target_ownership(slate.assign(ownership=shaken_ownership(slate, settings, rng)), settings)
        players = slate.assign(on_slate=True, real_own=version, points=0.0)
        misses = F.ownership_misses(F.Week("t", players, np.zeros((0, 9), dtype=np.int64), pd.DataFrame()),
                                    settings, versions=150, seed=k)
        crowding.append(misses["crowding"]["real's percentile"].to_numpy())
        levels.append(misses["levels"].loc[misses["levels"]["players"] >= 10, "real's percentile"].to_numpy())
    assert ((np.mean(crowding, axis=0) > 25) & (np.mean(crowding, axis=0) < 75)).all()
    assert ((np.mean(levels, axis=0) > 25) & (np.mean(levels, axis=0) < 75)).all()


def test_field_check_ownership_only_fits_the_weeks(contest_files, tmp_path, capsys):
    folder = contest_files["folder"]
    main(["field-check", str(folder / "2026-11-08_198000900.csv"), str(folder / "2026-11-08_198000902.csv"),
          "--ownership-only", "--projections-dir", str(folder / "projections"), "--entries-dir",
          str(folder / "dkentries"), "--out", str(tmp_path)])
    with open(tmp_path / "ownership_fit.json") as fh:
        fit = json.load(fh)
    assert set(fit) == {"all weeks", "2026-11-08_198000900", "2026-11-08_198000902"}
    assert len(fit["all weeks"]["log_sd"]) == len(fit["all weeks"]["at_pct"]) == 6
    assert (tmp_path / "2026-11-08_198000902" / "ownership_levels.csv").exists()
    assert "the games that had started" in capsys.readouterr().out
