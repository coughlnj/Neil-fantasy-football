"""Default settings. Any of these can be overridden with a JSON file (--config)."""
from __future__ import annotations

import copy
import json

POSITIONS = ("QB", "RB", "WR", "TE", "DST")

# How each kind of entrant stacks and pairs players in the opponent field (what the weights mean:
# field.stacking and field.pairing below, and ffsim.field.PAIRING). Fitted on the 6 December 2026
# Flea Flicker, its field built from the real ownership, to each kind's share of lineups with one,
# two and three of the quarterback's pass catchers and with one and two opposing ones, and to how
# much more often each kind of pair shares a lineup than its players' ownership alone would give
# (`ffsim field-check`).
_STACKING = {
    "single entry": {"first_teammate": 13.3, "more_teammates": 2.8, "third_teammate": 2.0, "opponent": 1.7,
                     "opponent_more": 1.5},
    "2-19 entries": {"first_teammate": 21.8, "more_teammates": 5.3, "third_teammate": 2.8, "opponent": 3.0,
                     "opponent_more": 2.3},
    "20-149 entries": {"first_teammate": 43.3, "more_teammates": 7.6, "third_teammate": 3.8, "opponent": 3.9,
                       "opponent_more": 2.1},
    "150 entries": {"first_teammate": 65.7, "more_teammates": 8.0, "third_teammate": 3.3, "opponent": 3.8,
                    "opponent_more": 2.0},
}
_PAIRING = {
    "single entry": {"dst_vs_qb": 0.17, "dst_with_qb": 1.6, "player_facing_dst": 0.53, "rb_with_own_dst": 1.8,
                     "catcher_with_own_dst": 1.2, "rb_with_qb": 1.7, "rb_facing_qb": 1.4, "rb_with_own_catcher": 0.93,
                     "catchers_one_team": 0.77, "catchers_facing": 1.2, "rb_facing_catcher": 1.1, "rbs_facing": 1.4},
    "2-19 entries": {"dst_vs_qb": 0.15, "dst_with_qb": 1.3, "player_facing_dst": 0.45, "rb_with_own_dst": 2.1,
                     "catcher_with_own_dst": 1.1, "rb_with_qb": 2.8, "rb_facing_qb": 2.2, "rb_with_own_catcher": 0.9,
                     "catchers_one_team": 0.83, "catchers_facing": 1.3, "rb_facing_catcher": 1.3, "rbs_facing": 1.6},
    "20-149 entries": {"dst_vs_qb": 0.1, "dst_with_qb": 0.77, "player_facing_dst": 0.26, "rb_with_own_dst": 2.2,
                       "catcher_with_own_dst": 0.86, "rb_with_qb": 2.7, "rb_facing_qb": 2.5,
                       "rb_with_own_catcher": 0.72, "catchers_one_team": 0.82, "catchers_facing": 1.4,
                       "rb_facing_catcher": 1.3, "rbs_facing": 1.0},
    "150 entries": {"dst_vs_qb": 0.069, "dst_with_qb": 0.5, "player_facing_dst": 0.16, "rb_with_own_dst": 2.0,
                    "catcher_with_own_dst": 0.74, "rb_with_qb": 2.2, "rb_facing_qb": 2.4, "rb_with_own_catcher": 0.65,
                    "catchers_one_team": 0.84, "catchers_facing": 1.3, "rb_facing_catcher": 1.3, "rbs_facing": 0.73},
}


def _group(name: str, share: float, sharpness: float, best_of: float) -> dict:
    """One kind of builder in the field, with its kind of entrant's stacking and pairing."""
    kind = name.split(",")[0]
    return {"name": name, "share": share, "sharpness": sharpness, "best_of": best_of,
            "stacking": dict(_STACKING[kind]), "pairing": dict(_PAIRING[kind])}


DEFAULTS: dict = {
    # What the floor and ceiling columns mean, as percentiles of a player's outcomes.
    "floor_percentile": 0.10,
    "ceiling_percentile": 0.90,
    # Lowest score a player can post.
    "lower_bound": {"QB": 0.0, "RB": 0.0, "WR": 0.0, "TE": 0.0, "DST": -4.0},
    # Used when a floor or ceiling is missing or inconsistent (as multiples of the mean).
    "fallback_floor_ratio": 0.45,
    "fallback_ceiling_ratio": 1.65,
    # Correlations between players in the same game. The skill-position values began as
    # published DFS figures and were then checked against every game from 2024 to
    # mid-2026 (707 games): they were within about 0.05 of the real figures and were left
    # alone. The links involving a defence, and between the two lead running backs, were
    # off by 0.1 or more and are set from that data.
    "correlation": {
        "same_team": {
            "QB-QB": -0.20, "QB-RB": 0.08, "QB-WR": 0.42, "QB-TE": 0.32, "QB-DST": -0.15,
            "RB-RB": -0.12, "RB-WR": 0.02, "RB-TE": 0.02, "RB-DST": 0.06,
            "WR-WR": 0.03, "WR-TE": 0.00, "WR-DST": -0.10,
            "TE-TE": -0.05, "TE-DST": -0.12,
        },
        "opponent": {
            "QB-QB": 0.20, "QB-RB": 0.05, "QB-WR": 0.12, "QB-TE": 0.08, "QB-DST": -0.30,
            "RB-RB": -0.10, "RB-WR": 0.05, "RB-TE": 0.02, "RB-DST": -0.25,
            "WR-WR": 0.08, "WR-TE": 0.05, "WR-DST": -0.20,
            "TE-TE": 0.03, "TE-DST": -0.07,
            "DST-DST": -0.18,
        },
        # Players projected below these means get proportionally weaker correlations
        # (a third-string receiver is tied less tightly to the quarterback).
        "depth_reference": {"QB": 15.0, "RB": 12.0, "WR": 12.0, "TE": 9.0, "DST": 1.0},
        "min_depth_factor": 0.25,
        # A quarterback who scores more by running is tied less tightly to pass catchers.
        # Links between a QB and WRs/TEs are scaled by his passing share relative to a
        # typical QB's. Per-player values come from an optional rush_share column.
        "typical_qb_rush_share": 0.12,
    },
    # Each quarterback's links to his own pass catchers scaled by how his points have moved
    # with theirs over his recent starts (qblinks.py), for the default and hybrid simulators.
    "qb_links": True,
    # Each team's simulated total given the spread real teams' totals show for what they were
    # expected to score (teamspread.py), for the default and hybrid simulators. Real totals vary
    # by nearly the same amount for strong and weak offences; left alone, both simulators spread
    # a team in proportion to its projection, giving strong offences' stacks too much upside.
    "team_spread": True,
    # DraftKings classic rules.
    "site": {
        "salary_cap": 50000,
        "roster": {"QB": 1, "RB": 2, "WR": 3, "TE": 1, "DST": 1},
        "flex_positions": ["RB", "WR", "TE"],
    },
    # How opponents build lineups.
    "field": {
        # The figures below are measured from the 8 November 2026 $5 Flea Flicker
        # (118,855 entries).
        "min_salary": 48000,
        # Share of lineups by salary left unspent: $0, $100, $200-400, $500-900,
        # $1,000-1,900, $2,000 or more.
        "unspent_salary": [0.469, 0.229, 0.234, 0.057, 0.010, 0.001],
        # How strongly opponents stack, as multipliers on a pass catcher's chance of being
        # picked once the lineup's quarterback is chosen: the entrant's favourite among his
        # pass catchers, his others, and any left once two are in (third_teammate). Once the
        # lineup holds one of his own, the opposing team's pass catchers get the bring-back
        # weight (opponent), and opponent_more once one of them is in too. Stack shapes are not
        # set in advance; they follow from the slate (a quarterback with cheap, popular
        # teammates gets double-stacked more). Used when groups is None: the 150-entry players'.
        "stacking": dict(_STACKING["150 entries"]),
        # Kinds of builder in the field: the four kinds of real entrant, by how many entries
        # they play, with their measured shares and their own stacking and pairing weights (see
        # _STACKING and _PAIRING above). Each kind mixes two styles: lineups guided by
        # ownership, with a sharpness (below 1 spreads picks toward less popular players), and
        # a smaller share of optimizer-style lineups, each the highest-projected of best_of
        # draws, which make most of the duplicates. Shares, sharpness and best_of were fitted on
        # the 8 and 15 November contests, with each week's field built from its actual
        # ownership, to each kind's average projection, chalkiness, spread and duplicated
        # lineups. Set to None for a single uniform field.
        "groups": [
            _group("single entry", 0.1176, 0.65, 1), _group("single entry, optimizer", 0.0116, 1.0, 40),
            _group("2-19 entries", 0.2362, 0.7, 1), _group("2-19 entries, optimizer", 0.0384, 1.0, 40),
            _group("20-149 entries", 0.176, 0.85, 1), _group("20-149 entries, optimizer", 0.0386, 1.0, 40),
            _group("150 entries", 0.3282, 0.95, 1), _group("150 entries, optimizer", 0.0534, 1.0, 40),
        ],
        # How entrants pair the rest of the lineup, as multipliers on a player's chance of being
        # picked once another is in (1 = no effect; ffsim.field.PAIRING says what each pairs).
        # Each kind of entrant has its own (groups above, where dst_vs_qb is the defense facing
        # the quarterback); these are the 150-entry players', used when groups is None.
        "pairing": {k: v for k, v in _PAIRING["150 entries"].items() if k != "dst_vs_qb"},
        "dst_vs_qb_penalty": _PAIRING["150 entries"]["dst_vs_qb"],  # weight multiplier for a DST facing the lineup's QB
        "flex_weight": {"RB": 1.0, "WR": 1.0, "TE": 0.35},
        "calibration_rounds": 12,
        "calibration_lineups": 8000,
        # Share of lineups whose flex is a RB / WR / TE, e.g. {"RB": 0.4, "WR": 0.5, "TE": 0.1}.
        # None takes it from the ownership totals per position. When set, ownership is
        # rescaled within each position to fit.
        "flex_split": None,
        # Projected ownership is an estimate. Lineups are graded against this many opponent
        # fields, each built from ownership shaken by the provider's typical miss, with the
        # simulated slates shared out between them. 1 uses the projected ownership as given.
        "ownership_scenarios": 4,
        # Size of that miss: spread (sd) of each player's log(actual / projected) at these
        # projected ownership levels, and how the two sides of a game split the field's
        # attention: one side's quarterback, pass catchers and defense gain what the other
        # side's lose, by a draw of sd game_split_sd (running backs miss on their own). Fitted
        # on the 6 December 2026 Flea Flicker and the 1 pm games of 13 December (`ffsim
        # field-check --ownership-only`). Without the split, those misses are the size the 8
        # and 15 November contests gave (within 0.03 at every level from 1.7%).
        "ownership_error": {"at_pct": [0.7, 1.7, 4.3, 8.5, 16.0, 35.0], "log_sd": [0.70, 0.50, 0.35, 0.27, 0.21, 0.16],
                            "game_split_sd": 0.15, "split_positions": ["QB", "WR", "TE", "DST"]},
    },
    # How candidate lineups are built.
    "candidates": {
        "min_salary": 48500,
        "min_stack": 1,            # pass catchers required alongside the QB
        "allow_dst_vs_qb": False,
        # Most players (QB, RB, WR, TE) from one team in our lineups: 4 allows a quarterback with
        # three of his pass catchers, never a fifth teammate. None for no limit. Opponents' lineups
        # are left as the field builds them.
        "max_per_team": 4,
        "blend_range": [0.25, 0.75],  # weight on a simulated slate vs the mean projection
        # The wide search: lineups are sampled around the players the optimizer favours,
        # screened on a few simulations against part of the field, then re-sampled
        # around the survivors.
        "search_rounds": 2,
        "screen_sims": 1000,
        "screen_field": 5000,
        "stack_mix": {"none": 0.03, "single": 0.42, "double": 0.55},
        "bringback_rate": 0.5,
        "flex_weight": {"RB": 1.0, "WR": 1.0, "TE": 0.35},
    },
    # Play-by-play simulator. game_plan_sd: how much a team's lean toward the pass varies from
    # one game to the next (in log-odds), beyond what the score and clock explain. Fitted so the
    # spread of a team's pass share matches real games (see `ffsim pbp-check`). 0 turns it off.
    # exit_rate: chance per game that a running back, receiver or tight end leaves partway
    # through (injury or benching), his later targets and carries going to teammates. Fitted
    # so starters vanish after halftime, fall below a fifth of their usage after halftime,
    # and score near zero about as often as in real games (2024 to mid-2026).
    # run_quality: how strongly an offence's quality (its edge, fitted to its projected points)
    # applies to designed runs relative to dropbacks. In real games (2024 to mid-2026) a team
    # expected to score 28.5 gains 0.65 more yards per carry than one expected to score 16.5,
    # but 2.1 more per pass. Applied fully, the simulator gave 1.08 more per carry, so strong
    # offences ran for far too much (Dallas averaged 5.5 a carry on 22 November). 0.6 matches
    # the real slope; see the "by expected points" table in `ffsim pbp-check`.
    # form_sd: how much each offence's quality varies from one game to the next around what
    # its line or projection says (its form on the day). Fitted so that, replaying 2021 to
    # week 13 of 2026 with their lines, team points, game totals and margins swing around the
    # line as much as in real games (`ffsim pbp-check`). Before touchdowns were replayed
    # realistically (December 2026), long touchdowns came half again too often and supplied
    # that swing instead.
    "pbp": {"game_plan_sd": 0.25, "form_sd": 0.11, "exit_rate": {"RB": 0.13, "WR": 0.11, "TE": 0.09}, "run_quality": 0.6},
}


def load_settings(path: str | None = None) -> dict:
    settings = copy.deepcopy(DEFAULTS)
    if path:
        with open(path) as fh:
            _merge(settings, json.load(fh))
    return settings


def _merge(base: dict, override: dict) -> None:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
