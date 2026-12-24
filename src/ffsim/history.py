"""Past NFL weeks rebuilt as slates, from the public nflverse data (scripts/fetch_nflverse.py),
for testing the simulators walk-forward (see walkforward.py).

For a past week this gives what a simulator would have been handed before kickoff: each
player's projected mean, floor and ceiling, built only from earlier games, plus what every
player actually scored. Everything that shapes a projection is measured from earlier
seasons (how points move with the betting line, how far real scores land from a
projection), so nothing is set by hand and nothing from the week itself leaks in.

The projections are deliberately simple: a recency-weighted average of past DraftKings
points, scaled by the team's implied total. Both simulators get the same inputs, so the
test measures what a simulator adds (the spread of each player's outcomes and how players
move together), not the projections.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import qblinks, rblinks
from .pbp.players import defence_points

SKILL = ["QB", "RB", "WR", "TE"]
# Codes the schedule used before teams moved; the other files already use today's.
OLD_CODES = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
# Where nflverse and the simulators (DraftKings) spell a team differently.
DK_CODES = {"LA": "LAR"}
HALF_LIFE = 4.0              # games: a game this many back counts half as much in a projection
TRAINING_SEASONS = 3         # earlier seasons used to measure how projections relate to results
MIN_MEAN = 1.5               # skill players projected below this are left off the slate
KEEP = {"RB": 4, "WR": 6, "TE": 3}   # most players per team and position kept on a slate


def dk_points(stats: pd.DataFrame) -> pd.Series:
    """DraftKings classic points from nflverse weekly player stats."""
    s = stats.fillna(0)
    fumbles = s["sack_fumbles_lost"] + s["rushing_fumbles_lost"] + s["receiving_fumbles_lost"]
    two_point = s["passing_2pt_conversions"] + s["rushing_2pt_conversions"] + s["receiving_2pt_conversions"]
    return (0.04 * s["passing_yards"] + 4 * s["passing_tds"] - s["passing_interceptions"] + 3 * (s["passing_yards"] >= 300)
            + 0.1 * s["rushing_yards"] + 6 * s["rushing_tds"] + 3 * (s["rushing_yards"] >= 100)
            + s["receptions"] + 0.1 * s["receiving_yards"] + 6 * s["receiving_tds"] + 3 * (s["receiving_yards"] >= 100)
            - fumbles + 2 * two_point + 6 * (s["special_teams_tds"] + s["fumble_recovery_tds"]))


def load_player_games(directory: str, seasons: list[int]) -> pd.DataFrame:
    """Every regular-season game of every QB, RB, WR and TE, with DraftKings points."""
    frames = []
    for season in seasons:
        path = os.path.join(directory, f"stats_player_week_{season}.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} is missing; run scripts/fetch_nflverse.py")
        s = pd.read_csv(path, low_memory=False)
        s = s[(s["season_type"] == "REG") & s["position"].isin(SKILL + ["FB"])].copy()
        s["position"] = s["position"].replace({"FB": "RB"})
        s["dk_points"] = dk_points(s)
        r = s[["receptions", "receiving_yards", "receiving_tds", "receiving_fumbles_lost", "receiving_2pt_conversions"]].fillna(0)
        s["rec_points"] = (r["receptions"] + 0.1 * r["receiving_yards"] + 6 * r["receiving_tds"] + 3 * (r["receiving_yards"] >= 100)
                           - r["receiving_fumbles_lost"] + 2 * r["receiving_2pt_conversions"])
        frames.append(s.rename(columns={"player_id": "gsis_id", "player_display_name": "name", "opponent_team": "opponent"})[
            ["season", "week", "game_id", "gsis_id", "name", "position", "team", "opponent", "dk_points",
             "rec_points", "attempts", "targets", "carries"]])
    out = pd.concat(frames, ignore_index=True)
    out["t"] = out["season"] * 100 + out["week"]
    return out.sort_values(["gsis_id", "t"]).reset_index(drop=True)


def load_schedule(path: str, seasons: list[int]) -> pd.DataFrame:
    """One row per team per regular-season game: opponent, points scored, betting line
    (implied points), and the quarterback who started."""
    g = pd.read_csv(path)
    g = g[(g["game_type"] == "REG") & g["season"].isin(seasons) & g["spread_line"].notna() & g["total_line"].notna()].copy()
    for col in ("home_team", "away_team"):
        g[col] = g[col].replace(OLD_CODES)
    # nflverse spread_line: positive when the home team is favoured.
    home_implied = (g["total_line"] + g["spread_line"]) / 2
    side = lambda team, opp, pts, opp_pts, implied, qb: pd.DataFrame({
        "season": g["season"], "week": g["week"], "game_id": g["game_id"], "team": g[team], "opponent": g[opp],
        "points": g[pts], "opp_points": g[opp_pts], "implied": implied, "qb_id": g[qb]})
    out = pd.concat([side("home_team", "away_team", "home_score", "away_score", home_implied, "home_qb_id"),
                     side("away_team", "home_team", "away_score", "home_score", g["total_line"] - home_implied, "away_qb_id")],
                    ignore_index=True)
    out["opp_implied"] = np.concatenate([g["total_line"].to_numpy(), g["total_line"].to_numpy()]) - out["implied"].to_numpy()
    out["t"] = out["season"] * 100 + out["week"]
    return out


def defence_games(plays: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
    """DraftKings points for each team's defence and special teams in each game, counted the
    way the play-by-play simulator counts them (pbp.players.defence_points). A game not yet
    played (the schedule has its line but no score) has none."""
    schedule = schedule[schedule["points"].notna() & schedule["opp_points"].notna()]
    p = plays[plays["season_type"] == "REG"]
    scrimmage = p["kind"].isin(["dropback", "rush"]) & p["down"].between(1, 4)
    td = p["touchdown"] == 1
    tallies = {
        # by the offence that suffered it
        "sacks": p[scrimmage & (p["sack"] == 1)].groupby(["game_id", "posteam"]).size(),
        "interceptions": p[scrimmage & (p["interception"] == 1)].groupby(["game_id", "posteam"]).size(),
        "fumbles_lost": p[scrimmage & (p["fumble_lost"] == 1)].groupby(["game_id", "posteam"]).size(),
        # by the team that scored it
        "defence_td": p[scrimmage & td & (p["td_team"] == p["defteam"])].groupby(["game_id", "td_team"]).size(),
        "return_td": p[p["kind"].isin(["punt", "kickoff", "field_goal"]) & td].groupby(["game_id", "td_team"]).size(),
        "safeties": p[scrimmage & (p["safety"] == 1)].groupby(["game_id", "defteam"]).size(),
    }
    tally = pd.DataFrame({k: v.rename_axis(["game_id", "team"]) for k, v in tallies.items()}).fillna(0.0)
    games = schedule.merge(tally, left_on=["game_id", "team"], right_index=True, how="left").fillna(
        {k: 0.0 for k in tallies})
    games = games.sort_values(["game_id", "team"]).reset_index(drop=True)
    pairs = games.groupby("game_id").filter(lambda g: len(g) == 2)
    first, second = pairs.iloc[0::2].reset_index(drop=True), pairs.iloc[1::2].reset_index(drop=True)
    box = {name: np.vstack([first[name].to_numpy(float), second[name].to_numpy(float)])
           for name in ["points", *tallies]}
    out = pd.concat([first.assign(dk_points=defence_points(box, 0)), second.assign(dk_points=defence_points(box, 1))],
                    ignore_index=True)
    return out[["season", "week", "t", "game_id", "team", "opponent", "implied", "opp_implied", "dk_points"]]


class History:
    """Everything needed to rebuild past weeks as slates."""

    def __init__(self, nflverse_dir: str, plays: pd.DataFrame, seasons: list[int]):
        self.seasons = list(seasons)
        self.games = load_player_games(nflverse_dir, self.seasons)
        self.schedule = load_schedule(os.path.join(nflverse_dir, "games.csv"), self.seasons)
        # A quarterback is projected from the games he started. Relief appearances (a quarter
        # of mop-up, a half after an injury) gave backups tiny averages, and then scores like
        # any starter's when they started, which made low projections look far more volatile
        # than a projection made for a starter is.
        starts = self.schedule[["season", "week", "team", "qb_id"]].rename(columns={"qb_id": "starter"})
        g = self.games.merge(starts, on=["season", "week", "team"], how="left")
        relief = (g["position"] == "QB") & g["starter"].notna() & (g["gsis_id"] != g["starter"])
        self.games = g[~relief.to_numpy()].drop(columns="starter").reset_index(drop=True)
        self.defence = defence_games(plays, self.schedule)
        self.rosters = pd.concat([pd.read_csv(os.path.join(nflverse_dir, f"roster_weekly_{s}.csv"), low_memory=False,
                                              usecols=["season", "week", "team", "position", "status", "full_name", "gsis_id"])
                                  for s in self.seasons], ignore_index=True)
        self.rosters["team"] = self.rosters["team"].replace(OLD_CODES)
        self.rosters["position"] = self.rosters["position"].replace({"FB": "RB"})
        injuries = []
        for s in self.seasons:
            path = os.path.join(nflverse_dir, f"injuries_{s}.csv")
            if os.path.exists(path):
                injuries.append(pd.read_csv(path, low_memory=False, usecols=["season", "week", "gsis_id", "report_status"]))
        self.injuries = pd.concat(injuries, ignore_index=True) if injuries else pd.DataFrame(
            columns=["season", "week", "gsis_id", "report_status"])
        self._states()
        self.qb_starts = qblinks.starts(self.games, self.schedule)
        self.rb_pairs = rblinks.pairs(self.games, self.schedule)
        self.rb_shares = rblinks.catch_shares(self.games)

    def _states(self) -> None:
        """Each player's recency-weighted average after each of his games (and of his team's
        implied total in those games), so a projection for any later week is a lookup."""
        g = self.games.merge(self.schedule[["season", "week", "team", "implied"]], on=["season", "week", "team"], how="left")
        g["implied"] = g["implied"].fillna(g["implied"].mean())
        by = g.groupby("gsis_id", sort=False)
        g["pts_state"] = by["dk_points"].transform(lambda s: s.ewm(halflife=HALF_LIFE).mean())
        g["imp_state"] = by["implied"].transform(lambda s: s.ewm(halflife=HALF_LIFE).mean())
        g["n_state"] = by.cumcount() + 1
        self.games = g

    def _before(self, rows: pd.DataFrame) -> pd.DataFrame:
        """For (gsis_id, t) rows, the player's state after his last game before t."""
        state = self.games[["gsis_id", "t", "pts_state", "imp_state", "n_state"]].sort_values("t")
        rows = rows.sort_values("t")
        return pd.merge_asof(rows, state, on="t", by="gsis_id", allow_exact_matches=False)

    def _training(self, season: int) -> pd.DataFrame:
        """Player games from the seasons before `season`, each with the projection inputs a
        week-by-week rebuild would have had, for measuring how they relate to results."""
        rows = self.games[(self.games["season"] < season) & (self.games["season"] >= season - TRAINING_SEASONS)]
        rows = self._before(rows[["gsis_id", "t", "position", "dk_points", "implied"]]).dropna(subset=["pts_state"])
        return rows

    def calibration(self, season: int) -> dict:
        """What the earlier seasons say about turning a player's past average into a
        projection for `season`: how strongly points follow the implied total, the overall
        level, how far results land from the projection, and the same for defences."""
        rows = self._training(season)
        prior = rows.groupby("position")["dk_points"].median().to_dict()
        raw = self._shrink(rows, prior)
        ratio = (rows["implied"] / rows["imp_state"]).clip(0.5, 2.0).to_numpy()
        actual = rows["dk_points"].to_numpy()
        best = None
        for e in np.arange(0.0, 1.55, 0.1):
            pred = raw * ratio ** e
            level = float((pred * actual).sum() / (pred * pred).sum())
            err = float(((actual - level * pred) ** 2).mean())
            if best is None or err < best[0]:
                best = (err, float(e), level)
        _, elasticity, level = best
        rows = rows.assign(mean=level * raw * ratio ** elasticity)
        spread = {}
        for pos, part in rows.groupby("position"):
            edges = np.quantile(part["mean"], [1 / 3, 2 / 3])
            band = np.searchsorted(edges, part["mean"])
            r = part["dk_points"] / part["mean"].clip(lower=0.5)
            spread[pos] = (edges, [tuple(np.quantile(r[band == b], [0.1, 0.9])) for b in range(3)])
        d = self.defence[(self.defence["season"] < season) & (self.defence["season"] >= season - TRAINING_SEASONS)]
        slope, intercept = np.polyfit(d["opp_implied"], d["dk_points"], 1)
        resid = d["dk_points"] - (intercept + slope * d["opp_implied"])
        return {"prior": prior, "elasticity": elasticity, "level": level, "spread": spread,
                "dst": (float(intercept), float(slope), float(np.quantile(resid, 0.1)), float(np.quantile(resid, 0.9)))}

    @staticmethod
    def _shrink(rows: pd.DataFrame, prior: dict) -> np.ndarray:
        """Past average pulled toward the position's typical game when there is little history."""
        n = rows["n_state"].to_numpy(float)
        p = rows["position"].map(prior).to_numpy(float)
        return (n * rows["pts_state"].to_numpy(float) + p) / (n + 1.0)

    def slate(self, season: int, week: int, calib: dict, qb_links: bool = False,
              rb_links: bool = False) -> tuple[pd.DataFrame, pd.Series]:
        """The week as a slate in the simulators' format (name, position, team, opponent,
        salary, mean, floor, ceiling, ownership, game, gsis_id), and what each player who
        played actually scored (indexed like the slate; NaN for those who did not play).
        With qb_links, each quarterback also gets his own link to his pass catchers
        (qblinks.py), measured from his starts before the week. With rb_links, each lead back
        gets his own link to his quarterback by his catch share before the week (rblinks.py)."""
        t = season * 100 + week
        sched = self.schedule[self.schedule["t"] == t]
        roster = self.rosters[(self.rosters["season"] == season) & (self.rosters["week"] == week)
                              & (self.rosters["status"] == "ACT") & self.rosters["position"].isin(SKILL)
                              & self.rosters["team"].isin(sched["team"])]
        out_ids = self.injuries[(self.injuries["season"] == season) & (self.injuries["week"] == week)
                                & self.injuries["report_status"].isin(["Out", "Doubtful"])]["gsis_id"]
        roster = roster[roster["gsis_id"].notna() & ~roster["gsis_id"].isin(out_ids)].drop_duplicates("gsis_id").assign(t=t)
        p = self._before(roster).merge(sched[["team", "opponent", "implied", "qb_id"]], on="team")
        # A starting quarterback with no earlier games (a rookie) gets the typical quarterback game.
        debut = p["pts_state"].isna() & (p["gsis_id"] == p["qb_id"])
        p.loc[debut, ["pts_state", "imp_state", "n_state"]] = np.column_stack(
            [np.full(debut.sum(), calib["prior"]["QB"]), p.loc[debut, "implied"], np.zeros(debut.sum())])
        p = p.dropna(subset=["pts_state"])
        ratio = (p["implied"] / p["imp_state"]).clip(0.5, 2.0)
        p["mean"] = calib["level"] * self._shrink(p, calib["prior"]) * ratio ** calib["elasticity"]
        # The quarterback who started (known before kickoff); other quarterbacks are left off.
        p = p[(p["position"] != "QB") | (p["gsis_id"] == p["qb_id"])]
        p = p[p["mean"] >= MIN_MEAN]
        p = p.sort_values("mean", ascending=False)
        p = p[p.groupby(["team", "position"]).cumcount() < p["position"].map(KEEP).fillna(1)]
        floor, ceiling = np.zeros(len(p)), np.zeros(len(p))
        for i, (pos, mean) in enumerate(zip(p["position"], p["mean"])):
            edges, bands = calib["spread"][pos]
            lo, hi = bands[int(np.searchsorted(edges, mean))]
            floor[i], ceiling[i] = mean * lo, mean * hi
        p = p.assign(floor=floor, ceiling=ceiling)
        intercept, slope, lo, hi = calib["dst"]
        p = p.assign(history_games=p["n_state"].astype(int))
        dst = sched.assign(position="DST", name=sched["team"] + " DST", gsis_id=sched["team"] + "_DST", history_games=99,
                           mean=intercept + slope * sched["opp_implied"])
        dst = dst.assign(floor=dst["mean"] + lo, ceiling=dst["mean"] + hi)
        cols = ["name", "position", "team", "opponent", "mean", "floor", "ceiling", "gsis_id", "history_games"]
        slate = pd.concat([p.rename(columns={"full_name": "name"})[cols], dst[cols]], ignore_index=True)
        for col in ("team", "opponent"):
            slate[col] = slate[col].replace(DK_CODES)
        slate["salary"] = 5000
        slate["ownership"] = np.nan
        slate["game"] = [" v ".join(sorted(pair)) for pair in zip(slate["team"], slate["opponent"])]
        # Games where a side has no quarterback (none listed as starting) cannot be played.
        has_qb = slate[slate["position"] == "QB"]["team"].unique()
        whole = slate.groupby("game")["team"].transform(lambda teams: teams.isin(has_qb).all() and teams.nunique() == 2)
        slate = slate[whole.astype(bool)]
        slate = slate.sort_values(["game", "team", "position", "mean"], ascending=[True, True, True, False]).reset_index(drop=True)
        if qb_links:
            slate["qb_link"] = slate["gsis_id"].map(qblinks.factors(self.qb_starts, t)).where(slate["position"] == "QB")
        if rb_links:
            slate = rblinks.assign(slate, *rblinks.links(self.rb_pairs, self.rb_shares, t))
        return slate, slate["gsis_id"].map(self.points(t))

    def points(self, t: int) -> pd.Series:
        """What each player who played in week t (season * 100 + week) scored, by gsis_id; a
        defence's by its team's code (nflverse's) and _DST."""
        played = self.games[self.games["t"] == t].set_index("gsis_id")["dk_points"]
        played = pd.concat([played, self.defence[self.defence["t"] == t].assign(
            gsis_id=lambda d: d["team"] + "_DST").set_index("gsis_id")["dk_points"]])
        return played[~played.index.duplicated()]
