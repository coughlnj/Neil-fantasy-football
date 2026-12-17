"""The field check (ffsim/fieldcheck.py): a contest's real field on its slate, measured alike
with the simulated fields. These use a made-up slate; the real contests aren't committed."""
import numpy as np
import pandas as pd
import pytest

from ffsim import fieldcheck as F
from ffsim.contest import Contest, generated_payouts
from ffsim.field import sample_field_by_group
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


def _slots(lineup: np.ndarray, players: pd.DataFrame, hidden: tuple = ()) -> str:
    """A lineup as a standings export writes it: DST, FLEX, QB, RB, RB, TE, WR, WR, WR. Players of
    the `hidden` positions read LOCKED, as before their games start."""
    by = {p: ["LOCKED" if p in hidden else players.loc[i, "name"] for i in lineup if players.loc[i, "position"] == p]
          for p in ("QB", "RB", "WR", "TE", "DST")}
    flex = next(by[p].pop() for p, n in (("RB", 2), ("WR", 3), ("TE", 1)) if len(by[p]) > n)
    return (f"DST {by['DST'][0]}  FLEX {flex} QB {by['QB'][0]} RB {by['RB'][0]} RB {by['RB'][1]} TE {by['TE'][0]} "
            f"WR {by['WR'][0]} WR {by['WR'][1]} WR {by['WR'][2]}")


def write_standings(path, lineups: np.ndarray, players: pd.DataFrame, users: list, points: np.ndarray,
                    hidden: tuple = ()) -> None:
    """A DraftKings standings export of `lineups` entered by `users`, with the players' real
    ownership and points listed beside them; every third lineup's `hidden` positions read LOCKED."""
    count = pd.Series(users).value_counts()
    seen: dict = {}
    rows = []
    for k, (lineup, user) in enumerate(zip(lineups, users)):
        seen[user] = seen.get(user, 0) + 1
        name = f"{user} ({seen[user]}/{count[user]})" if count[user] > 1 else user
        text = _slots(lineup, players, hidden if k % 3 == 0 else ())
        total = float(points[lineup].sum())
        rows.append([str(k + 1), str(1000 + k), name, "0", f"{total:.2f}", text])
    used = np.unique(lineups)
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
            "left_out": slate.loc[left_out, "name"]}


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
    assert (out["graded"]["real_copies"] >= 0).all()
    # Graded on the same slates, the real lineups rank alike against either field.
    assert grades.loc["all real", "rank corr weekly grading"] > 0.7
