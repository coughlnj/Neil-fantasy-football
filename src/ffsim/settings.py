"""Default settings. Any of these can be overridden with a JSON file (--config)."""
from __future__ import annotations

import copy
import json

POSITIONS = ("QB", "RB", "WR", "TE", "DST")

# How each kind of entrant stacks and pairs players in the opponent field (what the weights mean:
# field.stacking and field.pairing below, and ffsim.field.PAIRING). Fitted on the 6 and 13 December
# 2026 Flea Flickers together, each week's field built from its real ownership with each kind's leans
# (field.groups) in place, to each kind's share of lineups with one, two and three of the
# quarterback's pass catchers and with one and two opposing ones, and to how much more often each
# kind of pair shares a lineup than its players' ownership alone would give (`ffsim field-check`).
# Each weight moved by the two weeks' average miss.
_STACKING = {
    "single entry": {"first_teammate": 14.7, "more_teammates": 3.6, "third_teammate": 3.0, "opponent": 2.5,
                     "opponent_more": 1.9},
    "2-19 entries": {"first_teammate": 22.0, "more_teammates": 6.4, "third_teammate": 3.1, "opponent": 3.9,
                     "opponent_more": 2.6},
    "20-149 entries": {"first_teammate": 50.1, "more_teammates": 7.9, "third_teammate": 3.0, "opponent": 4.4,
                       "opponent_more": 2.0},
    "150 entries": {"first_teammate": 119.0, "more_teammates": 8.2, "third_teammate": 2.6, "opponent": 3.9,
                    "opponent_more": 1.4},
}
_PAIRING = {
    "single entry": {"dst_vs_qb": 0.17, "dst_with_qb": 1.7, "player_facing_dst": 0.46, "rb_with_own_dst": 1.9,
                     "catcher_with_own_dst": 1.2, "rb_with_qb": 1.9, "rb_facing_qb": 1.7, "rb_with_own_catcher": 0.87,
                     "catchers_one_team": 0.77, "catchers_facing": 1.1, "rb_facing_catcher": 1.1, "rbs_facing": 1.3},
    "2-19 entries": {"dst_vs_qb": 0.16, "dst_with_qb": 1.5, "player_facing_dst": 0.42, "rb_with_own_dst": 2.1,
                     "catcher_with_own_dst": 1.1, "rb_with_qb": 3.3, "rb_facing_qb": 2.8, "rb_with_own_catcher": 0.8,
                     "catchers_one_team": 0.82, "catchers_facing": 1.3, "rb_facing_catcher": 1.2, "rbs_facing": 1.4},
    "20-149 entries": {"dst_vs_qb": 0.10, "dst_with_qb": 0.82, "player_facing_dst": 0.24, "rb_with_own_dst": 2.1,
                       "catcher_with_own_dst": 0.91, "rb_with_qb": 3.2, "rb_facing_qb": 3.1,
                       "rb_with_own_catcher": 0.62, "catchers_one_team": 0.79, "catchers_facing": 1.4,
                       "rb_facing_catcher": 1.3, "rbs_facing": 0.95},
    "150 entries": {"dst_vs_qb": 0.046, "dst_with_qb": 0.44, "player_facing_dst": 0.14, "rb_with_own_dst": 1.9,
                    "catcher_with_own_dst": 0.72, "rb_with_qb": 2.7, "rb_facing_qb": 3.1, "rb_with_own_catcher": 0.51,
                    "catchers_one_team": 0.70, "catchers_facing": 1.2, "rb_facing_catcher": 1.1, "rbs_facing": 0.71},
}


def _group(name: str, share: float, sharpness: float, best_of: float, value_lean: float = 0.0,
           random_lean: float = 0.0, value_spread: float = 0.0) -> dict:
    """One kind of builder in the field, with its kind of entrant's stacking and pairing."""
    kind = name.split(",")[0]
    return {"name": name, "share": share, "sharpness": sharpness, "best_of": best_of, "value_lean": value_lean,
            "random_lean": random_lean, "value_spread": value_spread, "stacking": dict(_STACKING[kind]),
            "pairing": dict(_PAIRING[kind])}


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
    # Each lead running back's link to his own quarterback by the share of his points that came
    # from catches over his last twelve games (rblinks.py), for the default and hybrid
    # simulators: near zero for a back who scores on the ground, about double the typical link
    # for one who scores mostly by catching passes. The relation is fitted from every past game
    # on hand each time, so nothing here is set by hand.
    "rb_links": True,
    # Each team's simulated total given the spread real teams' totals show for what they were
    # expected to score (teamspread.py), for the default and hybrid simulators. Real totals vary
    # by nearly the same amount for strong and weak offences; left alone, both simulators spread
    # a team in proportion to its projection, giving strong offences' stacks too much upside.
    "team_spread": True,
    # Where Scrimmage's points sit. "projections": each player's points from the games are
    # scaled so their average is the projections file's, as the default and hybrid simulators'
    # are. "games": left as played, each team's total on its betting line. On 27 December 2026
    # the two differed by up to 8 points a team, and a portfolio picked on the games' own level
    # was picked for those gaps: +149% on fresh Scrimmage slates, +4% on the same slates at the
    # file's level, +2% on the hybrid's. Players' accuracy measured the same either way on the
    # weeks with a projections file (docs/simulator_plan.md, phase 9 step 6).
    "scrimmage_level": "projections",
    # DraftKings classic rules.
    "site": {
        "salary_cap": 50000,
        "roster": {"QB": 1, "RB": 2, "WR": 3, "TE": 1, "DST": 1},
        "flex_positions": ["RB", "WR", "TE"],
    },
    # How opponents build lineups.
    "field": {
        # Measured from the 8 November 2026 $5 Flea Flicker (118,855 entries).
        "min_salary": 48000,
        # Share of lineups by salary left unspent: $0, $100, $200-400, $500-900,
        # $1,000-1,900, $2,000 or more. The average of the 8 November, 6 December and 13
        # December Flea Flickers.
        "unspent_salary": [0.488, 0.234, 0.220, 0.0487, 0.0081, 0.0015],
        # How strongly opponents stack, as multipliers on a pass catcher's chance of being
        # picked once the lineup's quarterback is chosen: the entrant's favourite among his
        # pass catchers, his others, and any left once two are in (third_teammate). Once the
        # lineup holds one of his own, the opposing team's pass catchers get the bring-back
        # weight (opponent), and opponent_more once one of them is in too. Stack shapes are not
        # set in advance; they follow from the slate (a quarterback with cheap, popular
        # teammates gets double-stacked more). Used when groups is None: the 150-entry players'.
        "stacking": dict(_STACKING["150 entries"]),
        # Kinds of builder in the field: the four kinds of real entrant, by how many entries
        # they play, with their own stacking and pairing weights (see _STACKING and _PAIRING
        # above). Each leans from the field's ownership in its own way (_group's arguments after
        # the share): its sharpness (below 1 spreads picks toward less popular players); its
        # lean toward value, projected points per $1,000 (single and 2-19 entrants lean away
        # from it); and a taste for some players over others that casual and 150-entry players
        # share in opposite directions (random_lean: each field draws its own, as it can't be
        # known before the contest). Within a kind, some entrants chase value harder than others:
        # each lineup's value lean spreads around the kind's (value_spread). A share of single
        # and 2-19 entrants build as 150-entry players do ("sharp"). Every kind also has 0.2%
        # optimizer-style lineups, each the highest-projected of 20 draws leaning hard toward
        # value, which pile onto the lineups nearest the slate's best. Fitted on the 6 and 13
        # December 2026 Flea Flickers together, each with its field built from its real ownership,
        # to each kind's leans, spread of lineup projections and lineups near the best (`ffsim
        # field-check`), each setting moved by the two weeks' average miss; the kinds' shares are
        # the average of the 8 and 15 November and 6 and 13 December ones.
        # Set to None for a single uniform field.
        "groups": [
            _group("single entry", 0.0992, 1.49, 1, -2.08, 0.92, 0.96),
            _group("single entry, sharp", 0.0245, 0.61, 1, 2.36, -0.18, 1.34),
            _group("single entry, optimizer", 0.00025, 1.0, 20, 6.00),
            _group("2-19 entries", 0.2156, 1.35, 1, -1.54, 0.65, 0.96),
            _group("2-19 entries, sharp", 0.0675, 0.61, 1, 2.36, -0.18, 1.34),
            _group("2-19 entries, optimizer", 0.00057, 1.0, 20, 6.00),
            _group("20-149 entries", 0.2144, 0.82, 1, 1.06, 0.0, 1.52),
            _group("20-149 entries, optimizer", 0.00043, 1.0, 20, 6.00),
            _group("150 entries", 0.3769, 0.61, 1, 2.36, -0.18, 1.34),
            _group("150 entries, optimizer", 0.00076, 1.0, 20, 6.00),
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
        # field-check --ownership-only`); refitted on both weeks' final standings, within 0.01.
        # Without the split, those misses are the size the 8 and 15 November contests gave
        # (within 0.03 at every level from 1.7%).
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
        # How much of a portfolio may take one shape, as the largest share of its lineups
        # (shape.LIMITS names them; None or 1 for no limit). The simulator's best lineups are
        # mostly big game stacks, which win or lose together on a few games. Real top-1% lineups
        # in three $5 Flea Flickers (22 November, 6 and 13 December 2026) took five or more
        # players from one game 18% of the time and exactly four 33% (the whole field 10% and
        # 28%); before these limits our portfolios took five or more 32-55% of the time. By the
        # simulator's own grading the limits cost about a tenth of the portfolio's expected ROI
        # (13 December). Set to None to let the simulator choose freely.
        # Two more limits can be named and are off unless set: "own_back" (a quarterback with
        # his own running back) and "own_back_with_two_catchers" (the same with two or more of
        # his pass catchers: the four rarely all hit together, see the README). 0 leaves them out.
        "shape_limits": {"five_from_game": 0.20, "four_from_game": 0.40},
        # The largest share of a portfolio one quarterback may take (the general --max-exposure
        # limit covers everyone else); a quarterback given his own --exposure keeps that. None
        # for no separate limit.
        "max_qb_exposure": 0.25,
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
