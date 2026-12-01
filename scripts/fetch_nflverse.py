"""Download public nflverse data for a range of seasons into data/raw/.

    python scripts/fetch_nflverse.py 2016 2026            # everything listed below
    python scripts/fetch_nflverse.py 2016 2026 pbp stats   # only some datasets

Per season: play-by-play (data/raw/pbp/, as scripts/fetch_pbp.py writes it), weekly
player stats, snap counts, depth charts, injury reports, weekly rosters, on-field
participation, FTN charting. Once: the player ID table, Next Gen Stats, and the schedule
with betting lines. Files already downloaded are skipped, except the newest season's,
which upstream refreshes during the season. Standard library only.
"""
import os
import sys
import urllib.error
import urllib.request

RELEASE = "https://github.com/nflverse/nflverse-data/releases/download"
PER_SEASON = {
    # name: (url pattern, local path pattern, first season published)
    "pbp": (RELEASE + "/pbp/play_by_play_{s}.csv.gz", "data/raw/pbp/play_by_play_{s}.csv.gz", 1999),
    "stats": (RELEASE + "/stats_player/stats_player_week_{s}.csv", "data/raw/nflverse/stats_player_week_{s}.csv", 1999),
    "snaps": (RELEASE + "/snap_counts/snap_counts_{s}.csv", "data/raw/nflverse/snap_counts_{s}.csv", 2012),
    "depth": (RELEASE + "/depth_charts/depth_charts_{s}.csv", "data/raw/nflverse/depth_charts_{s}.csv", 2001),
    "injuries": (RELEASE + "/injuries/injuries_{s}.csv", "data/raw/nflverse/injuries_{s}.csv", 2009),
    "rosters": (RELEASE + "/weekly_rosters/roster_weekly_{s}.csv", "data/raw/nflverse/roster_weekly_{s}.csv", 2002),
    "participation": (RELEASE + "/pbp_participation/pbp_participation_{s}.csv", "data/raw/nflverse/pbp_participation_{s}.csv", 2016),
    "ftn": (RELEASE + "/ftn_charting/ftn_charting_{s}.csv", "data/raw/nflverse/ftn_charting_{s}.csv", 2022),
}
ONCE = {
    "players": (RELEASE + "/players/players.csv", "data/raw/nflverse/players.csv"),
    "ngs": [(RELEASE + f"/nextgen_stats/ngs_{kind}.csv.gz", f"data/raw/nflverse/ngs_{kind}.csv.gz")
            for kind in ("passing", "receiving", "rushing")],
    "schedule": ("https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv", "data/raw/nflverse/games.csv"),
}


def download(url: str, path: str, refresh: bool) -> None:
    if os.path.exists(path) and not refresh:
        print(f"have      {path}")
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            data = response.read()
    except urllib.error.HTTPError as error:
        print(f"missing   {url} ({error.code})")
        return
    with open(path + ".part", "wb") as fh:
        fh.write(data)
    os.replace(path + ".part", path)
    print(f"{len(data) / 1e6:7.1f} MB {path}")


def main(first: int, last: int, wanted: list[str]) -> None:
    wanted = wanted or list(PER_SEASON) + list(ONCE)
    for name in wanted:
        if name in PER_SEASON:
            url, path, since = PER_SEASON[name]
            for season in range(max(first, since), last + 1):
                download(url.format(s=season), path.format(s=season), refresh=season == last)
        elif name in ONCE:
            for url, path in ONCE[name] if isinstance(ONCE[name], list) else [ONCE[name]]:
                download(url, path, refresh=True)
        else:
            raise SystemExit(f"unknown dataset {name!r}; choose from {', '.join(list(PER_SEASON) + list(ONCE))}")


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else int(sys.argv[1]), sys.argv[3:])
