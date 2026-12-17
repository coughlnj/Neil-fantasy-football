"""Players as the official play-by-play names them, and who plays each role (phase 5 step 3).

The official text names a player by jersey number, initial and surname: "17-J.Allen". A
simulated event is written with the details of the real play the engine drew it from
(describe.sim_details); each player that play names becomes the simulated side's player in
the same role:

- the passer, the target and the ball carrier are the player layer's picks, which the engine
  logs play by play (`passer`, `receiver`, `carrier`);
- everyone else is the player of the same position group and depth on the simulated side, in
  the replayed game, as the real player was on their side in the real play's game; returners
  and kickoff kickers by their order among their team's.

`build` makes the table of each regular-season game's players: those who played in it (snap
counts) and those its text names, with

- the official name: the jersey and spelling the game's own text gives the player; for one it
  doesn't name, the week's roster jersey and the spelling the text gives them elsewhere (that
  season with that team first), else players.csv's short name;
- the position group (GROUP), from the week's roster, else the snap counts' position;
- the depth in the group: by snaps a game in the group's unit (offence, defence, kicking) in
  the team's earlier games that season, those who played in the unit in this game first; a
  player without an earlier game by this game's snaps;
- the returners' order (punts and kickoffs apart), by returns a game in the team's earlier
  games, those who returned in this game first; the kickoff kickers' likewise (some teams kick
  off with their punter or a specialist).

A name in a game's text is resolved to its player by the jersey and surname on either team's
roster that week (then by the surname among the game's players).
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd

# A name in the official text: jersey, initial, surname (2021's text adds a suffix to two).
TOKEN = re.compile(r"(?:(\d{1,2})-)?([A-Z][a-z]{0,2})\.((?:St\. |Van |Vander |De |)[A-Z][A-Za-z'\-]*)"
                   r"(?: (?:III|II|IV)(?![A-Za-z]))?")
UNKNOWN = "#P"
GROUP = {"QB": "QB", "RB": "RB", "HB": "RB", "FB": "RB", "WR": "WR", "TE": "TE",
         "T": "OL", "OT": "OL", "G": "OL", "OG": "OL", "C": "OL", "OL": "OL",
         "DE": "DL", "DT": "DL", "NT": "DL", "DL": "DL",
         "OLB": "LB", "ILB": "LB", "MLB": "LB", "LB": "LB",
         "CB": "CB", "DB": "CB", "FS": "S", "SS": "S", "S": "S", "SAF": "S",
         "K": "K", "P": "P", "LS": "LS"}
UNIT = {"QB": "off", "RB": "off", "WR": "off", "TE": "off", "OL": "off",
        "DL": "def", "LB": "def", "CB": "def", "S": "def", "K": "st", "P": "st", "LS": "st"}
# Where a group has no free player of the depth asked for: the nearest groups, in order.
RELATED = {"QB": ("RB", "WR"), "RB": ("WR", "TE"), "WR": ("TE", "RB"), "TE": ("WR", "OL"), "OL": ("TE", "DL"),
           "DL": ("LB", "OL"), "LB": ("DL", "S"), "CB": ("S", "LB"), "S": ("CB", "LB"), "K": ("P",), "P": ("K",),
           "LS": ("OL", "TE")}
RETURNS = ("PR", "KR")
# Special roles ranked by how often a player has them: punt and kickoff returners, kickoff kickers.
SPECIAL = RETURNS + ("KO",)
# A real player no table names (rare): the group of the role the field gives him.
FIELD_GROUP = {"passer": "QB", "target": "WR", "carrier": "RB", "interceptor": "CB", "kicker": "K", "punter": "P",
               "center": "LS", "holder": "P", "fc": "PR", "muffer": "PR", "downer": "CB", "blocker": "DL",
               "by": "LB", "player": "OL", "tk": "LB", "hit": "DL", "defended": "CB", "forced": "LB", "res": "DL",
               "to": "RB", "who": "OL"}


def _norm(s) -> str:
    return re.sub(r"[^a-z]", "", str(s).lower()) if isinstance(s, str) else ""


def _surname_ok(a: pd.Series, b: pd.Series) -> np.ndarray:
    """Whether a surname in the text (a) is the roster's (b), the shorter one a start of the
    longer (at least three letters)."""
    return np.array([bool(x) and bool(y) and (x == y or (len(x) >= 3 and y.startswith(x))
                                              or (len(y) >= 3 and x.startswith(y)))
                     for x, y in zip(a, b)], dtype=bool)


def _initial_ok(ini: pd.Series, first: pd.Series, football: pd.Series) -> np.ndarray:
    return np.array([isinstance(i, str) and ((isinstance(f, str) and f.startswith(i))
                                             or (isinstance(n, str) and n.startswith(i)))
                     for i, f, n in zip(ini, first, football)], dtype=bool)


def _files(directory: str, pattern: str, seasons) -> list[str]:
    files = sorted(glob.glob(os.path.join(directory, pattern)))
    if seasons is not None:
        files = [f for f in files if int(re.findall(r"(\d{4})", os.path.basename(f))[-1]) in set(seasons)]
    return files


# ------------------------------------------------------------------------------------ inputs
def read_text(pbp_dir: str = "data/raw/pbp", seasons=None) -> pd.DataFrame:
    """The regular season's plays: game, teams, the official text, who returned each kick and who
    kicked off."""
    cols = ["game_id", "play_id", "season", "week", "season_type", "home_team", "away_team", "posteam", "desc",
            "play_type", "kicker_player_id", "punt_returner_player_id", "kickoff_returner_player_id"]
    frames = [pd.read_csv(f, usecols=lambda c: c in cols, low_memory=False)
              for f in _files(pbp_dir, "play_by_play_*.csv.gz", seasons)]
    p = pd.concat(frames, ignore_index=True)
    p = p[p["season_type"] == "REG"].rename(columns={"game_id": "game"})
    return p.drop(columns="season_type").reset_index(drop=True)


def read_snaps(nflverse_dir: str = "data/raw/nflverse", seasons=None) -> pd.DataFrame:
    """Each regular-season game's players (snap counts), by their NFL player ID."""
    snaps = pd.concat([pd.read_csv(f) for f in _files(nflverse_dir, "snap_counts_*.csv", seasons)], ignore_index=True)
    snaps = snaps[snaps["game_type"] == "REG"]
    ids = pd.read_csv(os.path.join(nflverse_dir, "players.csv"), usecols=["gsis_id", "pfr_id"],
                      low_memory=False).dropna().drop_duplicates("pfr_id")
    snaps = snaps.merge(ids, left_on="pfr_player_id", right_on="pfr_id", how="inner")
    out = pd.DataFrame({"game": snaps["game_id"], "season": snaps["season"], "week": snaps["week"],
                        "team": snaps["team"], "player": snaps["gsis_id"], "spos": snaps["position"],
                        "off": snaps["offense_snaps"].fillna(0), "def": snaps["defense_snaps"].fillna(0),
                        "st": snaps["st_snaps"].fillna(0)})
    return out.drop_duplicates(["game", "team", "player"]).reset_index(drop=True)


def read_roster(nflverse_dir: str = "data/raw/nflverse", seasons=None) -> pd.DataFrame:
    """The weekly rosters of the regular season: jersey, position, names and status."""
    cols = ["season", "week", "team", "gsis_id", "jersey_number", "position", "depth_chart_position", "first_name",
            "last_name", "football_name", "status", "game_type"]
    r = pd.concat([pd.read_csv(f, usecols=lambda c: c in cols, low_memory=False)
                   for f in _files(nflverse_dir, "roster_weekly_*.csv", seasons)], ignore_index=True)
    r = r[(r["game_type"] == "REG") & r["gsis_id"].notna()].drop(columns="game_type")
    r = r.rename(columns={"gsis_id": "player", "jersey_number": "jersey"})
    r["jersey"] = pd.to_numeric(r["jersey"], errors="coerce")
    return r.drop_duplicates(["season", "week", "team", "player"]).reset_index(drop=True)


def read_people(nflverse_dir: str = "data/raw/nflverse") -> pd.DataFrame:
    cols = ["gsis_id", "short_name", "first_name", "last_name", "football_name", "position", "jersey_number"]
    p = pd.read_csv(os.path.join(nflverse_dir, "players.csv"), usecols=cols, low_memory=False)
    return p.dropna(subset=["gsis_id"]).drop_duplicates("gsis_id").rename(columns={"gsis_id": "player"})


def text_names(text: pd.DataFrame) -> pd.DataFrame:
    """Every name in each game's text: game, token ("17-J.Allen"), its jersey (NaN without),
    initial, surname and how often the game's text has it."""
    d = text[["game", "desc"]].dropna()
    found = d["desc"].str.extractall(f"({TOKEN.pattern})")
    if found.empty:
        return pd.DataFrame(columns=["game", "token", "jersey", "ini", "sur", "count"])
    found.columns = ["token", "jersey", "ini", "sur"]
    found["game"] = d["game"].reindex(found.index.get_level_values(0)).to_numpy()
    found["jersey"] = pd.to_numeric(found["jersey"], errors="coerce")
    by = found.groupby(["game", "token"], sort=False)
    out = by.agg(jersey=("jersey", "first"), ini=("ini", "first"), sur=("sur", "first"), count=("ini", "size"))
    return out.reset_index()


def resolve(tokens: pd.DataFrame, games: pd.DataFrame, roster: pd.DataFrame, snaps: pd.DataFrame) -> pd.DataFrame:
    """Each name of a game's text (text_names) as a player of either team: by the jersey and
    surname on the team's roster that week; a name the jersey doesn't find, by the surname and
    initial among the players of both teams that week, then that season. Where more than one
    fit: the one with the initial, who played in the game, active, with the most snaps.
    Returns game, token, team, player."""
    teams = games[["game", "season", "week", "home_team", "away_team"]]
    t = tokens[["game", "token", "jersey", "ini", "sur"]].merge(teams, on="game").reset_index(drop=True)
    t["tid"] = np.arange(len(t))
    t["s"] = t["sur"].map(_norm)
    r = roster[["season", "week", "team", "player", "jersey", "first_name", "last_name", "football_name",
                "status"]].copy()
    r["l"] = r["last_name"].map(_norm)
    played = snaps.assign(n=snaps["off"] + snaps["def"] + snaps["st"])[["game", "team", "player", "n"]]

    def candidates(frame, keys):
        parts = []
        for side in ("home_team", "away_team"):
            left = [k if k != "team" else side for k in keys]
            parts.append(frame.merge(r, left_on=left, right_on=keys, how="inner", suffixes=("", "_r")))
        c = pd.concat(parts, ignore_index=True)
        return c[_surname_ok(c["s"], c["l"])]

    found = candidates(t[t["jersey"].notna()], ["season", "week", "team", "jersey"])
    rest = t[~t["tid"].isin(found["tid"])]
    by_name = candidates(rest, ["season", "week", "team"])
    by_name = by_name[_initial_ok(by_name["ini"], by_name["first_name"], by_name["football_name"])]
    rest = rest[~rest["tid"].isin(by_name["tid"])]
    season_r = r.drop_duplicates(["season", "team", "player"], keep="last")
    parts = []
    for side in ("home_team", "away_team"):
        parts.append(rest.merge(season_r.drop(columns=["week", "jersey"]), left_on=["season", side],
                                right_on=["season", "team"], how="inner"))
    by_season = pd.concat(parts, ignore_index=True)
    if len(by_season):
        by_season = by_season[_surname_ok(by_season["s"], by_season["l"])
                              & _initial_ok(by_season["ini"], by_season["first_name"], by_season["football_name"])]
    c = pd.concat([found, by_name, by_season], ignore_index=True)
    c = c.merge(played, on=["game", "team", "player"], how="left")
    c["ini_ok"] = _initial_ok(c["ini"], c["first_name"], c["football_name"])
    c["played"] = c["n"].notna()
    c["act"] = c["status"].eq("ACT")
    c = c.sort_values(["tid", "ini_ok", "played", "act", "n"], ascending=[True, False, False, False, False],
                      na_position="last", kind="stable")
    c = c.drop_duplicates("tid")
    return c[["game", "token", "team", "player"]].reset_index(drop=True)


def _earlier(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """For each row (a player's game for a team), the mean of `cols` over their earlier games for
    that team that season (NaN with none)."""
    f = frame.sort_values(["season", "team", "player", "week"], kind="stable")
    g = f.groupby(["season", "team", "player"], sort=False)
    n = g.cumcount().to_numpy()
    out = pd.DataFrame(index=f.index)
    for c in cols:
        before = g[c].cumsum().to_numpy() - f[c].to_numpy()
        out[c] = np.where(n > 0, before / np.maximum(n, 1), np.nan)
    return out.reindex(frame.index)


def _rank(frame: pd.DataFrame, by: list[str], now: str, then: str) -> np.ndarray:
    """1, 2, ... within each `by` group: those with `now` > 0 first, then by `then` (their
    earlier games' mean; `now` for one without), then `now`, then the player ID."""
    key = frame[then].where(frame[then].notna(), frame[now])
    f = frame.assign(_on=(frame[now] > 0).astype(int), _key=key)
    f = f.sort_values(by + ["_on", "_key", now, "player"], ascending=[True] * len(by) + [False, False, False, True],
                      kind="stable")
    rank = f.groupby(by, sort=False).cumcount() + 1
    return rank.reindex(frame.index).to_numpy()


def table(text: pd.DataFrame, snaps: pd.DataFrame, roster: pd.DataFrame, people: pd.DataFrame,
          tokens: pd.DataFrame, resolved: pd.DataFrame) -> pd.DataFrame:
    """One row per game, team and player (who played, or whom the game's text names): his
    official name (`text`), position group, depth in it, and order among the team's punt and
    kickoff returners and kickoff kickers (`pr_rank`, `kr_rank`, `ko_rank`; 0 for none)."""
    games = text.drop_duplicates("game")[["game", "season", "week"]]
    base = snaps[["game", "season", "week", "team", "player", "spos", "off", "def", "st"]]
    named = resolved[["game", "team", "player"]].drop_duplicates()
    named = named.merge(base[["game", "team", "player"]], how="left", indicator=True)
    named = named[named["_merge"] == "left_only"].drop(columns="_merge").merge(games, on="game")
    t = pd.concat([base, named.assign(spos=None, off=0.0, **{"def": 0.0}, st=0.0)], ignore_index=True)
    t = t.merge(roster[["season", "week", "team", "player", "jersey", "position", "depth_chart_position"]],
                on=["season", "week", "team", "player"], how="left")
    t = t.merge(people[["player", "position", "jersey_number", "short_name", "first_name", "last_name"]]
                .rename(columns={"position": "listed"}), on="player", how="left")
    group = t["depth_chart_position"].map(GROUP)
    for col in ("position", "spos", "listed"):
        group = group.fillna(t[col].map(GROUP))
    t["group"] = group.fillna("OL")
    # Earlier games are those in the snap counts.
    early = _earlier(t[t["spos"].notna() | (t["off"] + t["def"] + t["st"] > 0)], ["off", "def", "st"])
    unit = t["group"].map(UNIT).to_numpy()
    now = np.select([unit == "off", unit == "def"], [t["off"], t["def"]], t["st"])
    then = np.select([unit == "off", unit == "def"], [early["off"].reindex(t.index), early["def"].reindex(t.index)],
                     early["st"].reindex(t.index))
    t["now"], t["then"] = now, then
    t["depth"] = _rank(t, ["game", "team", "group"], "now", "then")
    # Returners and kickoff kickers.
    kicks = text.assign(KO=text["kicker_player_id"].where(text["play_type"] == "kickoff"))
    for kind, col in (("PR", "punt_returner_player_id"), ("KR", "kickoff_returner_player_id"), ("KO", "KO")):
        n = kicks.dropna(subset=[col]).groupby(["game", col]).size().rename(kind)
        t = t.merge(n.rename_axis(["game", "player"]).reset_index(), on=["game", "player"], how="left")
        t[kind] = t[kind].fillna(0.0)
    early = _earlier(t, list(SPECIAL))
    for kind in SPECIAL:
        f = t.assign(now=t[kind], then=early[kind])
        on = (f["now"] > 0) | (f["then"] > 0)
        rank = np.zeros(len(t), dtype=int)
        rank[on.to_numpy()] = _rank(f[on], ["game", "team"], "now", "then")
        t[f"{kind.lower()}_rank"] = rank
    # Official names: the game's own, else the jersey of the week and the spelling of other games.
    tok = tokens.merge(resolved, on=["game", "token"])
    own = tok.sort_values("count", ascending=False, kind="stable").drop_duplicates(["game", "team", "player"])
    t = t.merge(own[["game", "team", "player", "token"]], on=["game", "team", "player"], how="left")
    tok["spelling"] = tok["ini"] + "." + tok["sur"]
    tok = tok.merge(games, on="game")
    spell_team = tok.groupby(["season", "team", "player", "spelling"])["count"].sum().reset_index() \
        .sort_values("count", ascending=False, kind="stable").drop_duplicates(["season", "team", "player"])
    spell_any = tok.groupby(["player", "spelling"])["count"].sum().reset_index() \
        .sort_values("count", ascending=False, kind="stable").drop_duplicates("player")
    t = t.merge(spell_team[["season", "team", "player", "spelling"]], on=["season", "team", "player"], how="left")
    t = t.merge(spell_any[["player", "spelling"]].rename(columns={"spelling": "spelling_any"}), on="player",
                how="left")
    initial = t["first_name"].fillna("").str[:1]
    plain = (initial + "." + t["last_name"].fillna("")).where(t["last_name"].notna())
    spelling = t["spelling"].fillna(t["spelling_any"]).fillna(t["short_name"]).fillna(plain).fillna(UNKNOWN)
    season_jersey = roster.sort_values("week").drop_duplicates(["season", "team", "player"], keep="last") \
        .set_index(["season", "team", "player"])["jersey"]
    jersey = t["jersey"].fillna(pd.Series(season_jersey.reindex(pd.MultiIndex.from_frame(
        t[["season", "team", "player"]])).to_numpy(), index=t.index)).fillna(t["jersey_number"])
    made = np.where(jersey.notna(), jersey.fillna(0).astype(int).astype(str) + "-", "") + spelling
    t["text"] = t["token"].fillna(pd.Series(made, index=t.index))
    keep = ["game", "season", "week", "team", "player", "text", "group", "depth", "pr_rank", "kr_rank", "ko_rank",
            "now", "off", "def", "st"]
    return t[keep].sort_values(["game", "team", "group", "depth"], kind="stable").reset_index(drop=True)


def tackler_roles(text: pd.DataFrame, resolved: pd.DataFrame, tab: pd.DataFrame) -> list:
    """How often each defensive role (group, depth) makes the tackle the official text names
    after a run or a catch: [((group, depth), share)], most first."""
    pattern = rf"for (?:-?\d+ yards?|no gain) \(({TOKEN.pattern})(?:[;,] ({TOKEN.pattern}))?\)"
    found = text["desc"].dropna().str.extractall(pattern)
    if found.empty:
        return []
    rows = text.reindex(found.index.get_level_values(0))
    names = pd.concat([pd.DataFrame({"game": rows["game"].to_numpy(), "posteam": rows["posteam"].to_numpy(),
                                     "token": found[c].to_numpy()}) for c in (0, 4)]).dropna(subset=["token"])
    names = names.merge(resolved, on=["game", "token"]).merge(tab[["game", "team", "player", "group", "depth"]],
                                                              on=["game", "team", "player"])
    names = names[(names["team"] != names["posteam"]) & names["group"].map(UNIT).eq("def")]
    share = names.groupby(["group", "depth"]).size()
    share = share / share.sum()
    return [(k, float(v)) for k, v in share.sort_values(ascending=False).items()]


def build(pbp_dir: str = "data/raw/pbp", nflverse_dir: str = "data/raw/nflverse", seasons=None,
          log=lambda msg: None) -> "Names":
    """The names table of the regular-season games of `seasons` (all on hand by default)."""
    text = read_text(pbp_dir, seasons)
    snaps, roster, people = read_snaps(nflverse_dir, seasons), read_roster(nflverse_dir, seasons), read_people(
        nflverse_dir)
    tokens = text_names(text)
    games = text.drop_duplicates("game")[["game", "season", "week", "home_team", "away_team"]]
    resolved = resolve(tokens, games, roster, snaps)
    tab = table(text, snaps, roster, people, tokens, resolved)
    log(f"names: {len(tab)} players' games, {len(resolved)} of {len(tokens)} names in the text resolved")
    return Names(tab, resolved, tackler_roles(text, resolved, tab))


# ------------------------------------------------------------------------------------ lookups
class Names:
    """Lookups on the names table: a name in a game's text to its player, a player's official
    name and role in a game, and the player of a role (`player`, `returner`, `cast`)."""

    def __init__(self, tab: pd.DataFrame, resolved: pd.DataFrame, tacklers: list | None = None):
        self.table = tab
        g, team, p = tab["game"].to_numpy(), tab["team"].to_numpy(), tab["player"].to_numpy()
        ranks = [tab[f"{kind.lower()}_rank"].astype(int) for kind in SPECIAL]
        self._info = dict(zip(zip(g, team, p), zip(tab["text"], tab["group"], tab["depth"].astype(int),
                                                   zip(*ranks))))
        self._order = {k: list(v) for k, v in tab.groupby(["game", "team", "group"], sort=False)["player"]}
        self._returners = {}
        for kind in SPECIAL:
            col = f"{kind.lower()}_rank"
            r = tab[tab[col] > 0].sort_values(col, kind="stable")
            for k, v in r.groupby(["game", "team"], sort=False)["player"]:
                self._returners[k + (kind,)] = list(v)
        busy = tab.assign(n=tab["off"] + tab["def"] + tab["st"]).sort_values("n", ascending=False, kind="stable")
        self._all = {k: list(v) for k, v in busy.groupby(["game", "team"], sort=False)["player"]}
        # A name in a game's text, and each player's own official name there.
        self._token = dict(zip(zip(tab["game"], tab["text"]), zip(tab["team"], tab["player"])))
        self._token.update(zip(zip(resolved["game"], resolved["token"]), zip(resolved["team"], resolved["player"])))
        self.tacklers = tacklers or []

    def resolve(self, game: str, token: str):
        """(team, player) of a name in a game's text, or None."""
        return self._token.get((game, token))

    def text(self, game: str, team: str, player: str) -> str | None:
        info = self._info.get((game, team, player))
        return info[0] if info else None

    def role(self, game: str, team: str, player: str):
        """(group, depth) of a player in a game, or None."""
        info = self._info.get((game, team, player))
        return (info[1], info[2]) if info else None

    def returner(self, game: str, team: str, player: str, kind: str) -> int:
        """A player's order among the team's returners of punts ("PR") or kickoffs ("KR"), or its
        kickoff kickers ("KO"); 0 if none."""
        info = self._info.get((game, team, player))
        return 0 if info is None or kind not in SPECIAL else info[3][SPECIAL.index(kind)]

    @staticmethod
    def _nearest(order: list, depth: int, taken) -> str | None:
        """The player at `depth` (1 first) if free, else the next deeper free, else the nearest
        shallower free one."""
        if not order:
            return None
        at = min(max(depth, 1), len(order)) - 1
        for i in list(range(at, len(order))) + list(range(at - 1, -1, -1)):
            if order[i] not in taken:
                return order[i]
        return None

    def player(self, game: str, team: str, group: str, depth: int, taken=()) -> str | None:
        """The player of a role on a team in a game, not one of `taken`: the group's player of that
        depth, else the nearest free one in it, else in the related groups (RELATED), else the
        team's busiest free player."""
        for g in (group,) + RELATED.get(group, ()):
            found = self._nearest(self._order.get((game, team, g), []), depth, taken)
            if found is not None:
                return found
        return self._nearest(self._all.get((game, team), []), 1, taken)

    def returner_player(self, game: str, team: str, kind: str, rank: int, taken=()) -> str | None:
        return self._nearest(self._returners.get((game, team, kind), []), rank, taken)

    def cast(self, real_game: str, real_teams: tuple, sim_game: str, sim_teams: tuple, names: list,
             seeds: dict | None = None, rng: np.random.Generator | None = None, out=(),
             ids: dict | None = None) -> dict:
        """The simulated side's player for each name a real play gives: `names` is [(name, field,
        side, returns)] in the order the play has them (side 0 the offence and 1 the defence, as
        the field implies; returns "PR" or "KR" for a returner, "KO" for a kickoff's kicker, else
        None); `seeds` names the simulated player of some of them (the player layer's picks:
        passer, target, ball carrier). Each other name is its real player's role in the real game
        (`real_teams`: offence, defence), played by the simulated side's player of that role in
        the simulated game (`sim_teams`); two names are never one player. A name no table holds
        is the role its field gives (FIELD_GROUP); an unnamed tackler (UNKNOWN) a role drawn as
        real tacklers' are (with `rng`). Players `out` of the game (their IDs) play no role.
        Returns {name: official name in the simulated game}; `ids`, when given, gets each name's
        (team, player)."""
        seeds = seeds or {}
        taken = set(p for p in seeds.values() if p) | set(out)
        cast: dict = {}
        for name, field, side, returns in names:
            if name in cast:
                continue
            player, team = None, None
            if seeds.get(name):
                player, team = seeds[name], sim_teams[0]
            else:
                found = None if name == UNKNOWN else self._token.get((real_game, name))
                role = None
                if found is not None:
                    real_team, real_player = found
                    side = 0 if real_team == real_teams[0] else 1 if real_team == real_teams[1] else side
                    rank = self.returner(real_game, real_team, real_player, returns) if returns else 0
                    if rank:
                        team = sim_teams[side]
                        player = self.returner_player(sim_game, team, returns, rank, taken)
                    role = self.role(real_game, real_team, real_player)
                elif name == UNKNOWN and self.tacklers and rng is not None:
                    i = int(rng.choice(len(self.tacklers), p=np.array([s for _, s in self.tacklers])
                                       / sum(s for _, s in self.tacklers)))
                    role = self.tacklers[i][0]
                if player is None:
                    team = sim_teams[side]
                    if role is None:
                        group = FIELD_GROUP.get(field, "OL")
                        if group in RETURNS:
                            player = self.returner_player(sim_game, team, group, 1, taken)
                            group = "WR"
                        role = (group, 1)
                    if player is None:
                        player = self.player(sim_game, team, role[0], role[1], taken)
            if player is None:
                continue
            taken.add(player)
            cast[name] = self.text(sim_game, team, player) or UNKNOWN
            if ids is not None:
                ids[name] = (team, player)
        return cast
