# Neil's Fantasy Football

Two command-line tools for DraftKings classic (full-roster) NFL tournaments:

1. **Simulator** – turns mean / floor / ceiling projections into thousands of simulated slates.
2. **Lineup analyzer** – builds lineups and ranks them by expected ROI in a given contest.

## Setup

```
pip install -e ".[dev]"
```

## Quick start (made-up sample slate)

```
ffsim sample-slate data/sample/projections.csv
ffsim simulate data/sample/projections.csv
ffsim field out/simulation.npz
ffsim lineups out/simulation.npz
```

`ffsim simulate` runs 50,000 slates by default, and `ffsim lineups` then takes about seven minutes on a 4-core machine, most of it sampling the opponent fields. It writes the 150-lineup portfolio to `out/portfolio.csv` and every graded lineup to `out/lineups.csv`. Without `--contest` it uses `contests/flea_flicker.json`.

## Projections file

A CSV with one row per player. Column names are flexible (`proj`, `own%`, `opp` and so on are recognised).

| Column      | Required | Notes                                                     |
|-------------|----------|-----------------------------------------------------------|
| `name`      | yes      |                                                           |
| `position`  | yes      | QB, RB, WR, TE, DST                                       |
| `team`      | yes      |                                                           |
| `opponent`  | yes      | Used to group players into games                          |
| `salary`    | yes      | DraftKings salary                                         |
| `mean`      | yes      | Projected DraftKings points                               |
| `floor`     | no       | Treated as the 10th percentile unless configured          |
| `ceiling`   | no       | Treated as the 90th percentile unless configured          |
| `ownership` | for `lineups` | Projected ownership, percent. If the file has `Large Field` and `Small Field` columns, large field is used; `--ownership "Small Field"` picks the other |
| `rush_share` | no      | For quarterbacks: share of projected points from rushing (0.35 or 35). Blank means a typical passer (0.12) |

## Using a DraftKings entries export

Reserve your entries on DraftKings, then download the entries file ("DKEntries.csv") from the lineup upload page. It lists your entries and every player on the slate with their ID, salary and game. Keep it in `data/raw/`, which is not committed.

```
ffsim dk-slate data/raw/DKEntries.csv
ffsim simulate projections.csv --dk data/raw/DKEntries.csv
ffsim lineups out/simulation.npz --entries data/raw/DKEntries.csv
```

- `dk-slate` lists the contests you have entered and saves the slate's players.
- With `--dk`, projections only need `name` and `mean` (plus floor, ceiling and ownership). Players are matched to DraftKings by name; position, team, opponent and salary come from DraftKings. Projected players it cannot match are listed and dropped.
- With `--entries`, `lineups` also writes `out/dk_upload.csv`, ready to upload: one portfolio lineup per entry in the contest, best first. The contest is matched by name; use `--contest-id` to pick another.

## How the simulator works

- Each player gets a skewed distribution (different spread below and above its centre, cut off at zero) fitted so its mean, floor and ceiling match the projections.
- Players in the same game are correlated by role: a quarterback with their own pass catchers, opposing offenses with each other, a running back with their own defense, and offenses against the opposing defense. Players in different games are independent.
- A quarterback with a `rush_share` above the typical 0.12 is tied less tightly to his and the opposing pass catchers, in proportion to how much less of his scoring comes from passing.
- Each quarterback's links to his own wide receivers and tight ends are scaled by his own history (see "Quarterback-specific links" below). This applies to the hybrid simulator too, and `"qb_links": false` in the settings turns it off.
- The slate's spread is shared between teams the way real teams' is: a team's total varies by nearly the same amount whether it is expected to score a lot or a little, so strong offences are drawn in and weak ones spread out (see "Team spread" below). This applies to the hybrid simulator too, and `"team_spread": false` turns it off.
- `out/simulation_report.csv` compares the simulated mean, floor and ceiling with the inputs for every player.

This simulates fantasy scores with game structure. It is not a play-by-play simulation. The correlation values in `src/ffsim/settings.py` have been checked against real DraftKings scores from every game from 2024 to mid-2026 (707 games, scores rebuilt from play-by-play). The skill-position values were already within about 0.05 of the real figures and were left alone. Those involving a defence were not, and are now set from the data: a quarterback and his own defence move slightly against each other (-0.14 in real games, where the old value gave +0.02), a running back gains much less from his own defence than assumed (0.05, not 0.19), a quarterback is hurt less by the opposing defence (-0.28, not -0.39), the two defences move against each other (-0.17), and so do the two lead running backs (-0.10). After the change the simulator is within 0.03 of real games on average across 32 pairs of roles. One gap remains: in a quarterback's best 5% of games the opposing quarterback and pass catchers do better than the simulator has them (about 0.65 standard deviations for the opposing quarterback, against 0.41 here and 0.50 for the play-by-play simulator). That rests on 67 games.

## How the lineup analyzer works

- **Opponents:** samples a field of lineups, one for every other entry in the contest (`--field 20000` is faster but makes ROI figures noisier: two 20,000-lineup samples moved a 150-lineup set's ROI by 20 points). See "The opponent field" below.
- **Candidates:** a wide search. An optimizer builds a few hundred lineups, each the best for a blend of the mean projections and one simulated slate. Then 200,000 lineups are sampled around the players those lineups favour, screened against part of the field, and re-sampled around the survivors. The best 5,000 go on to full grading.
- **Grading:** in every simulated slate each candidate is ranked against the field and paid from the contest's payout table. Duplicated lineups split prizes. Grading uses slates the search never saw, so a lineup is never graded on a slate it was built or screened on.
- **Team limit:** no lineup of ours takes more than four players (QB, RB, WR, TE) from one team, so a quarterback with three of his pass catchers is the most a stack can be (`"max_per_team"` in the candidates settings; `null` for no limit). The optimizer has it as a rule, sampled lineups over it are set aside before screening, and late swaps never add a fifth teammate. Defences do not count, and the opponent field is built as before.
- **Portfolio:** 150 lineups chosen as a set from the top 2,000 (see "Choosing the portfolio"), subject to a per-player exposure cap (65% of the lineups, `--max-exposure`; 25% for a quarterback), a limit on shared players, and limits on big game stacks (see "How the portfolio is built"). Saved to `out/portfolio.csv`.

### Choosing the portfolio

Expected winnings add up across lineups, so taking the top lineups one by one always has the highest expected ROI. It also tends to pick lineups that win or lose together. By default the portfolio is instead chosen to maximise the expected growth of a bankroll: each lineup is valued by what it adds in the slates where the lineups already chosen are not winning.

- `--bankroll DOLLARS` sets the bankroll (default: 20 times the cost of the entries). A smaller bankroll buys more diversification at the cost of expected ROI; a larger one moves toward the plain top lineups.
- `--bankroll 0` takes the top lineups one by one.
- `--exposure "Player Name=1.0"` gives one player his own exposure limit (here, none), leaving the cap on everyone else. Repeat it for more players.

Each run prints both versions side by side: expected ROI, chance of profit, median return, chance of a 5x return, and chance of losing half the entry cost.

### How the portfolio is built

Every `ffsim lineups` and `ffsim week` run ends with a build report: the portfolio beside the simulated field and beside real lineups, then the players it uses most with the field's projected ownership of each, and each game's share of its quarterbacks and stacks. It is saved as `portfolio_report.csv` and `portfolio_exposures.csv` beside the portfolio. On 13 December 2026's slate (a cut-down copy of the projections, hybrid simulator):

| | Portfolio, no limits | Portfolio, with limits | Simulated field | Real field | Real top 1% |
|-|-:|-:|-:|-:|-:|
| QB with one of his pass catchers | 12% | 23% | 55% | 50% | 41% |
| QB with two | 77% | 67% | 30% | 35% | 49% |
| QB with three or more | 11% | 10% | 3% | 3% | 4% |
| With an opposing running back | 35% | 23% | 17% | 20% | 20% |
| Most from one game: 1 or 2 | 1% | 5% | 24% | 23% | 15% |
| Most from one game: 3 | 21% | 35% | 42% | 39% | 34% |
| Most from one game: 4 | 43% | 40% | 21% | 28% | 33% |
| Most from one game: 5 or more | 35% | 20% | 13% | 10% | 18% |
| Average projection | 142.4 | 142.8 | 139.2 | | |
| Expected ROI on the slates it was picked on | +77% | +70% | | | |

The real columns are the three $5 Flea Flickers with final standings (22 November, 6 and 13 December 2026: 354,141 lineups, 3,569 of them in the top 1%), each lineup placed with that week's projections. "Most from one game" counts quarterbacks, backs, receivers and tight ends, not defences.

- **Why there are limits.** Left alone, the simulator's best lineups are mostly big game stacks. The lineups this tool gave for 29 November, 6, 13 and 20 December took five or more players from one game in 4%, 55%, 32% and 47% of lineups, and a back facing the quarterback in up to 54%. The simulator has a case: real five- and six-player game stacks, an opposing back included, beat its 99th percentile 0.7-1.0% of the time over 2019-2025 (ideal 1%; see "Testing the simulators on past weeks"), and real top-1% lineups took five or more from a game nearly twice as often as the field. But the top 1% still took five or more only 18% of the time, a portfolio that is half big game stacks wins or loses on a few games going off, and the replays of real contests have not shown the simulator ranking lineups finely enough to earn that.
- **The limits.** At most 20% of the portfolio with five or more players from one game and at most 40% with exactly four (`"shape_limits"` in the candidates settings: `five_from_game`, `four_from_game`; `four_from_team` and `opposing_back` can be limited the same way). That keeps the mix near the real top 1%'s. By the simulator's own grading it cost about a tenth of the portfolio's expected ROI on 13 December (+77% to +70% above; taking the top lineups one by one, +94% to +84%). `--no-shape-limits`, or `"shape_limits": null`, lets the simulator choose freely.
- **Quarterbacks.** No quarterback takes more than 25% of the portfolio (`"max_qb_exposure"`; one given his own `--exposure` keeps that).
- **Ownership is reported, not limited.** The portfolios carry more projected ownership than the field's average lineup (151% against 143% above), and so did the real top 1%: 22 points more than the field on average over the three contests, with 3.5 more projected points. Limiting it was tried on 13 December: taking only lineups under 150% total ownership (the simulated field averaged 145%) cost a fifth of the expected ROI (+85% to +69%, top lineups one by one) and took the lineups' average chance of a top-1% finish from 2.0% to 1.8%, so the report shows ownership and leverage and leaves them alone.
- **Small contests get the same mix.** The best-ranked lineups are mostly the biggest stacks, so upload files do not simply take the top of the ranking: every contest gets the best lineup first, then at each place the best lineup left whose kind (three or fewer from one game, four, five or more) is not yet over its share of the whole set.
- **Any lineup file.** `ffsim shape out/week/hybrid/simulation.npz "tool=out/week/ranked_set.csv" "other=another_builders_lineups.csv"` gives the same table for lineup files side by side (a portfolio, a DraftKings upload or entries file, or nine players per row), with each set's most-used players.

### The opponent field

ROI is only as good as the simulated opponents, so the field is built to hit explicit targets, all in the `field` section of `src/ffsim/settings.py`. Stacking is the exception: it is not a target but follows from the slate (see below).

| Target                         | Default                                         |
|--------------------------------|-------------------------------------------------|
| Player ownership               | Your projected ownership                        |
| Flex split between RB, WR, TE  | Implied by your ownership totals per position   |
| Salary left unspent            | 49% use the whole cap, 24% leave $100, 22% leave $200-400, 6% more |
| Defense facing the lineup's own QB | Rare (about 0.4%, as in real contests)      |

**Ownership is treated as an estimate.** The provider's projected ownership misses: across the 8 and 15 November contests, players projected at 1-3% landed about 50% above or below that, narrowing to about 20% for players above 25%, with no lean either way. The 6 and 13 December contests (`ffsim field-check`) gave the same from 1.7% up and wider misses below it (about 70% either way at 0.7%). They also showed the field crowding into one side of a game and leaving the other: one side's quarterback, pass catchers and defense come in above their projections together while the other side's come in below (about 15% either way, on top of each player's own miss). A lineup's ROI moves by about 20 points across ownership that plausible, so lineups are graded against four opponent fields (`field.ownership_scenarios`), each built from ownership shaken by those amounts (`field.ownership_error`), with the simulated slates shared out between them. Tested on both November weeks, ranking candidates this way agreed better with their ranking against the real ownership (rank correlation 0.80, against 0.70 from the projected ownership alone). Built alongside the main field and the search, the extra fields add about two minutes to a build on a 4-core machine. The shaking also lifts every lineup's ROI by about 14 points, which is now calibrated out (see "Reading the ROI numbers"). Set it to 1 to grade against the projected ownership as given.

The salary figures are the average of the 8 November, 6 December and 13 December 2026 $5 Flea Flickers (about 119,000 entries each). Real lineups shared with another entrant leave much less unspent than the rest (on 6 December $31-54 on average by kind of entrant, against $107-113), so this target shapes the duplicates too.

**Stacking follows the slate.** How often the real field double-stacks moves from week to week: lineups with two or more of the quarterback's own pass catchers were 35%, 33%, 40% and 45% of the 8, 15, 22 and 29 November Flea Flickers, highest when a popular quarterback had cheap, popular teammates (Lawrence with Meyers, Cameron and Strange on 29 November). So stack shapes are not set in advance. Each simulated lineup is drawn one pick at a time, each pick leaning toward or away from the players already in. Once a simulated entrant picks a quarterback, their favourite among his pass catchers becomes much more likely to be picked, his other pass catchers somewhat more likely, and a third less so than a second. Once the lineup holds one of his pass catchers, the opposing team's pass catchers (the bring-back) become more likely too, a second one less so (`stacking` in each entry of `field.groups`). The rest is drawn as usual, so a quarterback with several popular teammates gets doubled up and one with a single expensive receiver does not. Each kind of entrant has its own weights, fitted on the 6 and 13 December Flea Flickers together, each week's field built from its real ownership with each kind's leans in place (see below). Real against simulated, the field built from the real ownership and from ETR's projected ownership (as the weekly run builds it):

| Field | No pass catcher | Two or more | Three or more | Stacks with a bring-back |
|---|---|---|---|---|
| 6 Dec, real | 12.7% | 38.8% | 2.8% | 36.4% |
| 6 Dec, simulated from the real / ETR's ownership | 12.5 / 13.6% | 38.9 / 39.8% | 2.5 / 3.4% | 37.3 / 38.5% |
| 13 Dec, real | 10.5% | 36.0% | 2.3% | 44.8% |
| 13 Dec, simulated from the real / ETR's ownership | 10.3 / 10.8% | 36.9 / 35.4% | 3.0 / 3.1% | 44.0 / 45.0% |

Fitted on either week alone, the weights missed the other week by about twice what the fit on both misses either: over 17 stacking and pairing measures, 6 December's weights missed 13 December's real field by 0.14 on average (in logs) and 13 December's missed 6 December's by 0.15, while the fit on both misses them by 0.08 each. Both weeks were in that fit, so a week it didn't see will likely be missed by more. Measured with `ffsim field-check` (see "Checking the field against a real contest").

`ffsim field out/simulation.npz` prints what the sampled field actually looks like on each of these, plus the players whose field ownership is furthest from your projection. Add `--out out/field.csv` to save the lineups.

Ownership still has to be matched while lineups stack, which pushes up the receivers of a popular quarterback; the field's other weights are adjusted until ownership is matched, and where it cannot be (salaries make some targets impossible together) the report shows the gap. On real slates the largest gap is 1-2 points.

The field is made of the four kinds of real entrant, by how many entries they play, with each kind's measured share and its own stacking and pairing weights (single-entry players stack least: 30% of their lineups on 6 December had no pass catcher with the quarterback, against 6% for 150-entry players). Each kind also builds from the field's ownership in its own way (`field.groups`):

- **Sharpness:** how closely its picks follow the ownership (above 1 sharper, below 1 flatter).
- **Value lean:** toward or away from players who project more points per $1,000 than their position's average. Casual entrants lean away from value and toward the popular players, 150-entry players the other way.
- **Taste:** real kinds of entrant favour different players by more than those two leans explain. Each field draws a random lean for every player, and each kind follows it by its own weight (casual entrants strongly, 150-entry players slightly against it), so the kinds pull apart much as real ones do.
- **Value spread:** some entrants chase value harder than others, so each lineup draws its own value lean around its kind's.
- **Sharp share:** a fifth of single entrants' lineups and a quarter of 2-19 entrants' are built as 150-entry players build theirs (with their own kind's stacking and pairing). Real single entries are a mass of weak lineups and a share built like the big players'.
- **Optimizer-style lineups:** 0.2% of every kind's lineups are the highest-projected of 20 draws leaning hard toward value. They fill the few lineups very close to the best one.

Fitted on the 6 and 13 December Flea Flickers together, each week's field built from its real ownership, so the provider's ownership misses do not get in the way; the shares are the average of the 8 and 15 November and 6 and 13 December contests:

| Kind of entrant | Share | Sharpness | Value lean | Taste | Value spread | Sharp share |
|---|---|---|---|---|---|---|
| Single entry | 12.4% | 1.49 | -2.08 | 0.92 | 0.96 | 20% |
| 2-19 entries | 28.4% | 1.35 | -1.54 | 0.65 | 0.96 | 24% |
| 20-149 entries | 21.5% | 0.82 | 1.06 | 0.00 | 1.52 | - |
| 150 entries | 37.8% | 0.61 | 2.36 | -0.18 | 1.34 | - |

`ffsim field-check` measures each kind's leans: over the players at 0.5% owned or more, the log of the kind's ownership over the whole field's, set against each player's log ownership and his value. Real against the field built from the real ownership, on 6 December and then 13 December:

| Kind of entrant | Lean toward the popular players | Lean toward value | Left over (sd) |
|---|---|---|---|
| Single entry | 0.17 / 0.30, 0.24 / 0.22 | -1.10 / -1.27, -1.23 / -1.08 | 0.42 / 0.37, 0.37 / 0.34 |
| 2-19 entries | 0.13 / 0.20, 0.18 / 0.17 | -0.84 / -0.93, -0.86 / -0.78 | 0.25 / 0.22, 0.21 / 0.20 |
| 20-149 entries | -0.06 / -0.09, -0.09 / -0.09 | 0.26 / 0.26, 0.38 / 0.29 | 0.13 / 0.18, 0.15 / 0.16 |
| 150 entries | -0.19 / -0.33, -0.31 / -0.24 | 1.19 / 1.39, 1.40 / 1.13 | 0.29 / 0.28, 0.32 / 0.27 |

Real entrants leaned harder on 13 December, so the fit on both weeks leans harder than 6 December's entrants did and less than 13 December's. Fitted on either week alone, the kinds missed the other week's lean toward value by 0.34-0.38 on average, against 0.13-0.19 for the fit on both. Built from ETR's projected ownership, as in the weekly run, the field leans less than from the real ownership, which brings it nearer the real leans than the kinds fitted on 6 December alone (on value within 0.07 on average on 6 December and 0.32 on 13 December, against 0.26 and 0.40).

The field has about the real field's spread of lineup projections (on 6 December sd 7.10 points real, 6.63 from the real ownership and 6.18 from ETR's; on 13 December 9.19, 9.31 and 8.08) and its share of lineups at each distance below the slate's best lineup. On 6 December 0.48% of real lineups project within 4 points of it and 0.38-0.43% of simulated ones, and 60% project 15 or more below it, 60-61% of simulated ones. On 13 December 0.93% project within 4 points (0.98% from the real ownership, 1.23% from ETR's) and 70% 15 or more below (68% from the real ownership, 60% from ETR's, whose ownership was chalkier than the real one that week). Lineups near the best are held by another entrant about as often as real ones (less often on 6 December and more often on 13 December, 2-8 points from the best); casual entrants' lineups half as often (below).

Building around games (`pairing` in each entry of `field.groups`): after each pick the players left lean toward or away from it, by how the two stand to each other. The defense leans toward its own running backs, and away from the quarterback it faces and from players facing it. Running backs lean toward the quarterback and the quarterback's opponent, and away from their own pass catchers. Away from the quarterback's game, pass catchers facing each other lean together, and so do a running back and an opposing pass catcher, while two pass catchers of one team lean apart: lineups build a second game as real ones do. The kinds differ most here: single entries put the defense with its quarterback more often than their ownership alone would give, and a player against their own defense half as often, while 150-entry players do both much less (`ffsim.field.PAIRING` lists the weights).

`ffsim field-check` measures each kind of pair as a lift: how much more often its pairs share a lineup than their players' ownership alone would give. Real against simulated (from the real ownership), on 6 December before the pairing was fitted and now, and on 13 December now:

| Pair | 6 Dec real | Before | Now | 13 Dec real | Now |
|---|---|---|---|---|---|
| Two pass catchers of the quarterback's team | 1.51 | 1.72 | 1.48 | 1.42 | 1.44 |
| The quarterback with an opposing pass catcher | 1.56 | 1.85 | 1.57 | 1.63 | 1.55 |
| A running back with his own pass catcher | 0.89 | 1.04 | 0.83 | 0.97 | 1.07 |
| Pass catchers facing each other in a game other than the quarterback's | 0.51 | 0.36 | 0.47 | 0.45 | 0.48 |
| A player facing the lineup's defense | 0.32 | 0.26 | 0.32 | 0.32 | 0.33 |

The 6 and 13 December fields at full size, from ETR's projected ownership (the weekly run's) and from the real ownership:

| Measure | 6 Dec real | Projected ownership | Real ownership | 13 Dec real | Projected ownership | Real ownership |
|---|---|---|---|---|---|---|
| A player facing own defense | 7.1% | 7.6% | 7.5% | 6.3% | 7.2% | 6.9% |
| RB with own defense | 16.2% | 16.8% | 15.7% | 23.4% | 22.1% | 23.2% |
| QB with own RB / opposing RB | 17.0% / 22.8% | 15.9% / 27.5% | 15.8% / 24.9% | 21.4% / 16.9% | 21.7% / 16.8% | 21.3% / 14.3% |
| Both sides of a game other than the QB's | 50.5% | 49.0% | 49.0% | 42.0% | 43.8% | 44.1% |
| 5 or more from one game | 8.9% | 9.5% | 8.7% | 10.0% | 14.0% | 12.2% |
| Spread (sd) of projected lineup totals | 7.10 | 6.18 | 6.63 | 9.19 | 8.08 | 9.31 |
| Spread (sd) of lineup ownership (sum of log projected ownership) | 3.75 | 3.13 | 3.68 | 4.69 | 3.87 | 4.88 |
| Bottom 1% of projected lineup totals | 111.5 | 114.7 | 112.6 | 112.3 | 119.3 | 113.9 |
| Holds a player the projections leave out | 0.8% | 0% | 0% | 0.9% | 0% | 0% |
| Shares its lineup with another entry | 5.8% | 3.1% | 2.7% | 9.4% | 10.5% | 8.4% |
| In a group of 5+ identical lineups | 1.1% | 0.3% | 0.3% | 2.2% | 3.7% | 2.9% |
| Cash line / top 1% (scored on real results) | 138.6 / 173.4 | 141.0 / 175.9 | 138.9 / 174.2 | 161.8 / 202.3 | 158.7 / 201.0 | 160.9 / 202.7 |

Casual entrants' lineups are held by another entrant half as often as real ones (from the real ownership on 6 December 0.9% of single entries' against 2.3% and 1.2% of 2-19 entrants' against 3.0%; on 13 December 2.4% against 5.2% and 3.9% against 5.9%). Three-quarters of their lineups project 15 or more points below the best, and that far below it real lineups are shared 2 to 7 times as often as simulated ones (one 20 points below it was held by 25 entrants on 6 December): a builder that draws each lineup on its own rarely repeats a weak one.

Real entrants also tie their own lineups together. They enter some more than once, build around fewer quarterbacks and reuse cores of two and three players. On 6 December two of a 150-entry player's lineups shared 1.84 players, against 1.37 for the same lineups dealt at random; for 2-19 entrants 2.47 against 1.14. A 150-entry player's most-used trio was in 14.5% of its lineups (6.9% dealt at random), and it used 12.3 quarterbacks (17.9). The builder draws each lineup alone, so its entrants are like lineups dealt at random. A prototype that drew each entrant's lineups together reproduced most of these ties. Once each lineup was drawn the same way, the ties moved the payout lines by 0.2 points at most (the winning score down 0.12, the cash line up 0.2, as its lineups leaned a little toward popular players), far less than either line differs from the real field's slate by slate, and moved the grades and their order no more than one field differs from the next. So the builder still draws each lineup alone, and `ffsim field-check` measures each entrant's lineups as a set (see `docs/simulator_plan.md`, phase 6, step 5).

Known gaps:

- **Two contests.** The kinds of entrant, their stacking and pairing, and the ownership misses are fitted to 6 and 13 December together (the kinds' shares to four contests, the salary left to three). Fitted on either week alone, the stacking and pairing missed the other week by about twice what the fit on both misses either, so a week the fit hasn't seen will likely be missed by more than these two are. Each fit should be redone on every week as standings come in.
- **Flex split follows the ownership projections.** With actual ownership it matches; when the provider overstates running backs, so does the field.
- **Entrants' ties are measured, not drawn.** Some real entrants enter one lineup many times (one entered the same lineup 150 times on 8 November; 1.7% of 6 December's real lineups were entered more than once by their entrant), and their lineups share players and quarterbacks more than lineups drawn alone; the simulated field draws each lineup alone. On 6 December drawing them together didn't change the payout lines or grades beyond the noise; `ffsim field-check` reports the ties for each week added. Duplicates on 8 November stay low under every setting tried, which looks specific to that slate.
- **Casual entrants' duplicates.** Single and 2-19 entrants' lineups are held by another entrant half as often as real ones, and 20-149 entrants' three-quarters as often, so the weekly grading splits their prizes less. On 13 December the field from ETR's ownership copied 150-entry players' lineups too often instead (17% held by another entrant, against 9% real), and every kind's real lineups graded below what the real field gave them, by 2-12 points; on 6 December they graded within 1 point of it, apart from 150-entry players' 7 below.
- **Players ruled out.** 0.8% of 6 December's real lineups (1.9% of single entries') held a player the projections leave out, mostly players ruled out who then scored nothing; the simulated field never does. Otherwise the bottom 1% of simulated lineups now projects about as low as the real field's (112.6-114.7 points against 111.5).
- **Salary left.** Simulated lineups leave $126-131 unspent on average, against $111 in the real field on 6 December and $128 on 13 December: those that leave some leave more.
- **The top end depends on the week.** When one game turns into a shootout, the real field has more lineups built around it than the simulated one (15 November: top 1% at 229.4 real, 225 simulated); on 8 November and 6 December the simulated top end was slightly higher. The field now builds a second game as often as real lineups do (both sides of one in 50% of lineups on 6 December, against 42% before); whether that closes the 15 November gap needs those standings.

Output columns worth knowing:

| Column           | Meaning                                                                 |
|------------------|-------------------------------------------------------------------------|
| `adj_roi_pct`    | ROI estimate used for ranking (see below)                               |
| `roi_pct`        | Raw simulated ROI                                                       |
| `roi_se_pct`     | Standard error of the raw ROI                                           |
| `win_pct`, `top01_pct`, `top1_pct`, `cash_pct` | How often the lineup finishes first, top 0.1%, top 1%, in the money |
| `expected_dupes` | Expected number of opponents entering the identical lineup              |

### Reading the ROI numbers

- Raw tournament ROI is noisy: it swings on a handful of simulated first places. `adj_roi_pct` steadies it using the lineup's finish rates, which are far less noisy. More simulations (`ffsim simulate --sims 50000`) tighten both.
- **Calibrated to the rake.** All entries together win the prize pool, so the average entry must lose the rake (-15.9% in the Flea Flicker). Grading against the shaken-ownership fields broke that: replaying about 20,000 real entries from each of the 8, 15 and 22 November contests, the average real lineup graded at +0.1%, -3.3% and +2.3%, and a typical simulated lineup at about -2%. The shaking spreads the field's chalk around, so every lineup meets fewer duplicates than in a real contest, chalky lineups most (+15 to +20 points, against +5 to +9 for the least-owned fifth). Against one unshaken field the replay landed at -14.8%, -17.1% and -11.2%, with top-1% rates of 0.98%, 0.94% and 1.01%. So `lineups` and `grade` now also grade 1,500 typical lineups drawn fresh from the unshaken field, and divide every prize by whatever factor puts them back at the rake (the `Calibration:` line in the output, usually prizes scaled down by about 12%). This rescales ROI and prize figures only; the ranking, the picks and the finish rates are unchanged.
- **Judge a portfolio on fresh slates.** A portfolio is picked as the best of thousands of lineups on one set of simulated slates, so its ROI on those slates flatters it (by 15-25 points in past checks). `ffsim week` therefore simulates the slate again with another seed and grades the portfolio, and your own lineups, on those fresh slates. That figure is the one to go by.
- **What the replay says about the ranking.** Lineups the tool rates poorly really do finish poorly. Among real lineups it rated above the median, though, the higher-rated ones did no better over those three slates (top 10% by predicted ROI: 1.4% predicted top-1% rate, 1.0% actual). Most of its preference there is for lower ownership at the same projection, which paid on 15 November and lost badly on 22 November, when the chalk hit. Three slates cannot settle whether that preference is right.
- The simulated field only knows ownership. Real opponents also optimise, so real ROI will be lower than shown. Use the numbers to compare lineups, not as a profit forecast.

## Contests

A contest is a JSON file with `entry_fee`, `entries` and either an explicit `payouts` table (`contests/sample_small_gpp.json`) or `auto` settings that generate a typical top-heavy curve (`contests/typical_gpp.json`: $20 entry, 100,000 entries). `contests/flea_flicker.json` is the real payout table of the $5 Flea Flicker. The other two are illustrative; copy the real payout table from the contest page for real use. If only the top prizes are known, a `tail` block (`to`, `total`, `start`, `min_prize`) estimates the lower places.

## Other commands

- `ffsim diff old.csv new.csv` lists players whose projection moved between two files.
- `--config my.json` on `simulate` or `lineups` overrides any default in `src/ffsim/settings.py`, for example `{"floor_percentile": 0.15, "ceiling_percentile": 0.85}`.

## Asking construction questions

```
ffsim ask out/week/hybrid/simulation.npz --qb "Joe Burrow" --try "stack=1" --try "stack=2" --try "stack=2 bringback=yes"
ffsim ask out/week/scrimmage/simulation.npz --try "qb=Mac Jones with=Mike Evans, George Kittle" --try "qb=Mac Jones with=Mike Evans, Christian McCaffrey"
ffsim ask out/week/hybrid/simulation.npz --qb "Jared Goff" --try "stack=2" --try "stack=2 without=Jahmyr Gibbs"
```

For questions like "should I stack this quarterback with one receiver or two?" or "should my stacks bring one back?", each `--try` is a way of building, written as key=value pairs: `qb=`, `stack=` (exactly this many of the quarterback's own receivers and tight ends), `bringback=yes|no`, `with=` and `without=` (comma-separated players) and `label=`. `--qb`, `--with` and `--without` apply to every one. For each, 300 lineups (`--lineups`) are built the same way apart from that difference: drawn around projected ownership, each the highest-projected of 40 draws (`--quality`), inside the salary rules, and kept only if they meet the construction exactly. All of them are graded against the same simulated slates and the same opponent fields, and the table shows each construction's averages with two standard errors: adjusted ROI (the steadier figure the weekly run ranks by, about three times as precise as raw ROI, which a few simulated first places can swing), top-1% rate, raw ROI, cash rate, projection, ownership and salary. Each construction is then compared with the first, and called clearly better or worse only when both its adjusted ROI and its top-1% rate differ by more than their two standard errors. Its best lineups are listed, and every lineup is saved with its grade (`--out`).

On 6 December (hybrid simulator), Joe Burrow with two of his pass catchers beat Burrow with one: adjusted ROI -11.0% against -22.7% (+11.7 ± 4.1), top-1% rate 1.11% against 0.96% (+0.15 ± 0.05). Adding a bring-back to the double stack changed little (-10.6%, 1.10%).

It uses the first 10,000 simulated slates (`--sims`), which is plenty for averages over hundreds of lineups; a question takes about 20 seconds once the slate's opponent fields are built. Building them takes about five minutes the first time for a slate on a 4-core machine; they are kept in `out/.field_cache/` and reused by later questions and runs on the same slate (the weekly run keeps its fields there too, so with the same `--seed`, default 1, questions after a weekly run start straight away).

Compare constructions with each other rather than reading the ROI as a forecast, and ask the same question of both simulators: they can disagree, as on 6 December, when the hybrid valued the heavily owned Detroit-Atlanta game less because a big day there lifts most of the field too.

## Grading your own lineups

```
ffsim grade my_lineups.csv out/simulation.npz
```

Grades lineups you supply against the same simulated slates and opponent field: expected ROI, finish rates and expected duplicates for each, and how the whole set performs together. The file can be a DraftKings upload or entries file, or any CSV with nine players per row, given as DraftKings IDs, `Name (ID)` or names. Unreadable or illegal lineups are listed and skipped. Results go to `out/graded_lineups.csv` in the order given.

Lineups from elsewhere get an unbiased grade. Lineups this tool built are graded partly on slates it searched on, so expect their figure here to be a little flattering, though lower than the figure printed when they were chosen.

A grade also depends on the opponent field, and without `--seed` every grading samples a field of its own: grading the same 150 lineups twice moved their average by up to 16 points on the 13 December slate. To compare two sets, grade them in one file, as `ffsim week` does, or each with the same `--seed`; then they meet the same opponents on the same slates.

## During the games: live ranking and late swaps

Download the contest standings while games are in progress (for example at 2pm, 3pm and 3:30pm before the 4pm games), then:

```
ffsim live standings.csv --entries data/raw/DKEntries.csv --projections latest_projections.csv
```

Every opponent's real lineup and live score is in that file, so no simulated field is used. Only the points still to come are simulated: full projections for games not yet started, and a share for games in progress. How much of each game is left is worked out from the player-minutes remaining DraftKings reports for each entry.

It prints, and saves to `out/live/`:

- **Your lineups ranked by expected prize**, with rank and points now, players and salary still to start, projected points to come, projected final score, and the chance of finishing first, of a top-1% finish and of cashing.
- **Late swaps:** each lineup's players whose games have not started are rebuilt together, within the salary the lineup has left, so it can pay down at one position to pay up at another. Each open slot's alternatives are valued on their own first; the best few per slot, plus the best player at each lower price, are combined and every legal combination is graded. The best is found on half the simulations and recommended only if it also clearly gains on the other half; the rest are listed in `live_swaps.csv` with `made` false. `--swap-mode single` goes back to one-for-one swaps. On the 15 November 1:40pm export the full rebuild recommended changes to 22 lineups, 14 of them changing two or more players, for $13.66 of expected prizes against $9.14 from one-for-one swaps.
- **`dk_swap_upload.csv`**: the changed lineups, ready to upload to DraftKings.

DraftKings hides every player whose game has not started, in your lineups as well as opponents'. Pass the lineup file you uploaded with `--my-lineups` so your late-game players are known; entries that no longer match it (edited since) have theirs guessed and get no swap suggestions. Opponents' hidden players are filled in from projected ownership, so figures firm up as games start.

Your lineups are found by the entry IDs in your entries export (or `--user NAME`). A run takes about half a minute; `--sims 20000` is steadier and slower. A player in a game in progress is projected from his pre-game numbers scaled by time left, not from how his game is going. That was checked against 8,000 real player-games: how a player has done so far predicts almost nothing about the rest of his game (a weight of about 0.04 at halftime, against 0.91 on the pre-game expectation), so it is left out. Limits: a replacement goes into the same roster slot as the player he replaces (players are not moved between a position slot and the flex), and each lineup is changed on its own, without regard to your exposure across the set.

## Checking the field against a real contest

After a contest locks, DraftKings lets entrants download its standings, which list every lineup entered. Keep these in `data/raw/contests/` (not committed; they contain other entrants' usernames).

```
ffsim contest-report data/raw/contests/standings.csv --slate that-weeks-slate.csv
```

Single-game captain-mode contests are read too, with their own measures (duplicated lineups, and with a slate file, team splits, salary and captain position); the lineup tools themselves only build full-roster lineups.

It reports, overall and by how many entries each entrant has: flex use, duplicated lineups, stacking, salary used and average score, plus actual ownership. Compare it with `ffsim field` for the same slate. `--slate` is a CSV with name, team, opponent and salary for that week (the output of `ffsim dk-slate`, or a projections file); without it, stacking and salary are skipped.

`ffsim field-check` sets the simulated field the weekly run grades against beside a contest's real one (full-roster contests):

```
ffsim field-check data/raw/contests/2026-12-06_198386147.csv
```

Name each standings file `DATE_CONTESTID.csv`, with the slate's date. The command reads the projections as they stood at lock (that date's last copy in `data/raw/projections/`) and, where one is kept, the DraftKings entries export holding the contest (`data/raw/dkentries/`): its player pool places players the projections leave out, and its entry IDs mark your own lineups. It builds the field as the weekly run does, and again from the real ownership. It then compares the projected ownership with the real one (by level, position, salary and value, and how a team's or a game's players miss together, beside shaken versions drawn as the weekly run draws them), how lineups are built by kind of entrant and which players they put together (each kind of pair against what the two players' ownership alone would give, each quarterback's stacks, the most players from one game), how well they are built (each kind's lineups by how far they project below the slate's best lineup, with how often another entrant holds the same one; each kind's lean from the field's ownership toward value and toward the popular players; the duplicates; and the lineups holding a player the projections leave out, with their real points), how each entrant's lineups go together (the lineups it entered more than once, its exposures and quarterbacks, the cores they share and the players two of them share, beside the same lineups dealt at random and the simulated fields dealt alike), has a classifier tell real lineups from simulated ones, scores both fields' payout lines on the week's real points and on 10,000 simulated slates, and grades your entries and 500 real lineups of each kind against the real field and the simulated ones (counting apart the copies of a real lineup that its own entrant entered, which no other lineup meets). The tables are saved in `out/field_check/DATE_CONTESTID/`. Download the standings after the last game: DraftKings shows the players of games not yet started as LOCKED, and the command refuses such a file. `--ownership-only` reads one anyway and measures the ownership alone, of the games that had started. Given several weeks, the command also fits the ownership shaking on them all and saves the fit (`ownership_fit.json`) to compare with `field.ownership_error`. On the 6 December contest it took 15-20 minutes, half of it building the fields, which are kept for the next run. What it found is in phase 6 of `docs/simulator_plan.md`.

## The weekly run in one command

```
ffsim week projections.csv --entries DKEntries.csv --my-lineups my_150.csv --exposure "Player Name=1.0"
```

For one projections file this keeps a dated copy (`data/raw/projections/DATE_vN.csv`), lists whose projection moved since the previous copy, simulates the slate with the hybrid simulator and Scrimmage, builds a portfolio and DraftKings upload file from each, then simulates fresh slates with a different seed and grades the portfolio (`graded_portfolio_fresh.csv`) and any lineup files of yours on them, so both are judged on slates nothing was picked on. Every grading in the run meets one opponent field, from a seed of its own (2000, or `--seed` plus 2000, so never the field a portfolio was picked against). It then grades the two portfolios together on each simulator's fresh slates and reports each set on each simulator, and each set's average over the two (`same_field/comparison.csv`, with every set's graded lineups beside it); graded apart, each against a field of its own, a set's figure moved by up to 16 points between gradings. The set with the better average has its lineups ranked by their average over the simulators (`ranked_set.csv`: DraftKings IDs in upload order, best first), and with `--entries` that ranking fills every open entry in the export, contest by contest (`dk_upload_all_entries.csv`). A contest with fewer entries than the set has lineups takes the best lineup first and then keeps the set's mix of game stacks (the `upload_order` column of `ranked_set.csv`); taken strictly by rank, the first 10 of 13 December's 150 were eight lineups with five or more from one game and two with four. Entries already holding a lineup are left out of that file, so uploading it leaves them as they are. Results go to `out/week/hybrid/`, `out/week/scrimmage/` and `out/week/same_field/`, with a short `summary.txt` (each portfolio's ROI, most-used players, and how many lineups stack each quarterback with three of his pass catchers) and the full output in `run_log.txt`. Scrimmage joined the default and hybrid simulators by a rule fixed before the test (`ffsim verdict`, below): in the contest replays it ranked lineups as well as the hybrid did, and in the walk-forward its players' 99th percentiles were the best placed. Taken again on six weeks, the same rule took the default simulator out: Scrimmage ranked lineups better than it by 3.2 standard errors. Without its data (`--pbp-data`, `--nflverse-data`) the run skips Scrimmage with a note. `--engine both` runs the default and hybrid simulators, the usual run before Scrimmage joined it (the default's results in `out/week/classic/`), and `--engine classic`, `hybrid` or `scrimmage` one simulator only. `--engine all` runs the default, hybrid and play-by-play simulators and Scrimmage (`out/week/pbp/` for the play-by-play one) and grades the four sets against each other. The usual run leaves the play-by-play simulator out, as it trailed in the contest replays. Scrimmage's fresh run reuses the season and the share fit its first run readied, and every simulator's slates meet the same opponent fields. The portfolio options of `ffsim lineups` (`--max-exposure`, `--exposure`, `--bankroll`, `--portfolio`) apply. On the 13 December slate (Flea Flicker field, 50,000 slates) the usual run as it was then, with the default simulator too, took 39 minutes on the 4-core cloud machine, with 3.0 GB at the peak: 13 for the default simulator's part, building its pick's field and the grading field; 8 for the hybrid's and 17 for Scrimmage's, each building its pick's field afresh (Scrimmage's two runs took 5.4 and 3.4 minutes of that); and 2 for the comparison. Timed two days before, `--engine both` took 33 minutes: about 10 for each simulator's portfolio, 9 to build the grading field once, and 2 for every grading after that, the comparison included (43 minutes when each grading built a field of its own). In the usual run the same two parts took 21. With all four and `--seed`, so that the four picks met one field, the same slate took 38 minutes: 13 for the default simulator's part with both fields built, 3 for the hybrid's, 10 for the play-by-play simulator's, 11 for Scrimmage's and 2 for the comparison, with 3.3 GB at the peak. Without `--seed` each simulator's pick builds a field of its own, about 5 minutes more each.

## Speed

Grading runs on every processor core (`FFSIM_THREADS=2` would hold it to two) and sorts only the part of the field that can matter (the paid places and the top 1%). The four ownership-scenario opponent fields and the calibration lineups are built in separate processes while the main field is sampled and candidates are searched, and they are kept on disk for later commands on the same slate. None of this changes any result: rerun on the 6 December slate, every file the weekly run wrote, the live ranking with its swaps and a question's answer all came out identical to before. Times on the 4-core cloud machine:

| On the 6 December slate                                    | Before      | Now      |
|------------------------------------------------------------|-------------|----------|
| Weekly run, both simulators, opponent fields not yet built | 47-59 min   | 10.5 min |
| Grading 5,600 lineups over 40,000 simulated slates         | about 4 min | 30 s     |
| Live ranking with late swaps (`ffsim live`)                | 2.5 min     | 30 s     |
| A question (`ffsim ask`) after a weekly run                | 3 min       | 20 s     |

### On an NVIDIA graphics card

Grading can also run on an NVIDIA graphics card, through CuPy:

```
pip install -e ".[gpu]"
ffsim gpu-check
ffsim --gpu week projections.csv --entries DKEntries.csv
```

The first line installs CuPy for CUDA 12 together with the CUDA libraries it needs; the card needs an up-to-date NVIDIA driver. `ffsim gpu-check` grades a made-up slate the size of a large-field contest on the processor and on the card, names the card, times both and says whether the answers match. `--gpu` goes before the command name, for any command that grades lineups (or set `FFSIM_DEVICE=gpu`). Only grading runs on the card. Sampling opponent fields, the largest part of a run that has to build them, stays on the processor.

## Play-by-play simulator (experimental)

A second simulator plays each game snap by snap, so that game flow (a trailing team passing more, shootouts) and the box score it produces are realistic by construction. Every passing yard is a receiving yard. It is optional; the default simulator is still the one described above.

```
python scripts/fetch_pbp.py 2024 2026                              # public nflverse play-by-play data, into data/raw/pbp/
ffsim pbp-check                                                     # league-average simulated games against real ones
ffsim simulate projections.csv --dk DKEntries.csv --engine pbp      # a slate, played snap by snap
```

The output file is the same as the default simulator's, so `lineups`, `grade` and `field` work on it unchanged.

How it works:

- **Play calling** is a model of pass or run by down, distance, field position, score and time left, plus fourth-down decisions (go, kick or punt) and field-goal accuracy by distance. All are fitted to the data. Each team's own lean toward the pass this season is added.
- **Play results** are drawn from real plays run in a similar situation, so yardage, sacks, turnovers and long plays occur in their real proportions. Within a situation (play type, down, distance group, field zone) a play is drawn from those run nearest the ball, with the same yards to go where there are enough. A real touchdown that started closer to the goal line than the ball is now scores only as often as real plays that got that far went the extra distance; otherwise it stops short.
- **The clock** runs off real amounts of time, depending on whether the clock stopped and whether the offence is hurrying or protecting a lead. Halves, overtime, kickoffs, punts, penalties, safeties and returns for touchdowns are all played out.
- **Players.** Each target and carry goes to a player. A team's split starts from this season's usage (recent games counting most; targets by depth, carries by field zone) and is adjusted, with the offence's overall quality, until the simulated averages are close to the projections. That is how injuries and role changes in the projections carry through.
- **Scoring** is DraftKings classic, including yardage bonuses and defences.
- **Players leaving games.** A running back, receiver or tight end can leave a game partway through (injury or benching), and his later targets and carries go to teammates (`pbp.exit_rate`: 13%, 11% and 9% of games). Fitted to real games from 2024 to mid-2026: starters projected for 8+ who vanish after halftime (real / simulated: RB 2.6/2.3%, WR 6.9/6.2%, TE 8.0/6.6%) and who score near zero (RB 1.3/0.9%, WR 3.2/3.8%, TE 3.0/3.9%). Without it almost no simulated running back ever had a dud (0.3% near zero).
- **Strong offences gain more per pass, not much more per carry.** Each offence's quality (its edge, fitted so it averages its projected points) applies to designed runs at 60% of its strength (`pbp.run_quality`). In real games from 2024 to mid-2026, a team expected to score 28.5 gained 0.65 more yards per carry than one expected to score 16.5, but 2.1 more per pass. At full strength the simulator gave 1.08 more per carry, so high-total offences ran for too much: Dallas averaged 5.5 a carry and 159 rushing yards on 22 November, now 5.2 and 148. `ffsim pbp-check` prints the comparison by expected points; rushing yards per carry now sit within about 0.1 of real games in every band with enough games (27-30 expected points: real 4.90, simulated 4.94). Fantasy points barely move, since every player is anchored to his projection; what changes is how a big day happens, a little more through the air and a little less on the ground.
- **Game plans.** A team's lean toward the pass also varies from one game to the next, beyond what the score and clock explain (`pbp.game_plan_sd` in the settings, in log-odds). The size is fitted so the spread of a team's pass share matches real games; it moves volume between the passing and running games without changing how much scoring swings.
- **Form on the day.** Each offence's quality also varies from one game to the next around what its projection says (`pbp.form_sd`, 0.11). The size is fitted so team points, game totals and winning margins swing around the betting line as much as in real games.
- **Anchoring.** Each player's simulated results are finally scaled so his average equals his projection exactly. The spread of his outcomes, and how players move together, come from the simulated games; the supplied floors and ceilings are not used.

Checks so far:

| Check | Result |
|-------|--------|
| League-average games against real ones, 2021 to week 13 of 2026 | Plays, pass and rush volume within 2% on each; points 2% low (22.2 against 22.6), and 4% low in 2024-26 (22.0 against 23.0). On a slate each team's quality is fitted to its projected points, so this level does not carry over |
| Simulated 10th / 90th percentiles against the provider's floors / ceilings, players projected 10+ | WR 5.5 / 27.4 against 5.4 / 27.9; RB 7.3 / 28.1 against 6.8 / 29.2; QB 9.0 / 26.3 against 8.2 / 26.7 |
| Simulator's own player averages before anchoring | Within 0.3 points of the projections on average |
| Opposing QB's extra points when a QB has a top-2% game (real 6.7) | 4.6, against 3.4 for the default simulator |

The last three rows were measured before the December 2026 changes to touchdowns and form described below.

`ffsim pbp-check` also replays every real game 30 times at the quality the betting line implied, and compares how much real and simulated games vary around that line (763 games, 2024 to week 13 of 2026):

| Spread (sd) around the line | Real | Simulated, no game plans | Simulated, with game plans | Simulated, with game plans and form |
|-------|------|------|------|------|
| Team points | 8.94 | 8.63 | 8.67 | 9.03 |
| Game total points | 12.95 | 12.56 | 12.68 | 13.02 |
| Winning margin | 12.32 | 11.85 | 11.83 | 12.51 |
| Share of plays that are dropbacks | 0.097 | 0.084 | 0.096 | 0.097 |
| Dropbacks | 7.96 | 6.74 | 7.36 | 7.39 |
| Rushes | 6.68 | 6.26 | 6.78 | 6.89 |
| Passing yards | 66.6 | 59.3 | 62.5 | 63.1 |

Until December 2026 scoring swung as much as real games without any form, but partly for the wrong reason. A real touchdown drawn from a play that started nearer the goal line scored from wherever the ball was, so long touchdowns came far too often. With both offences average, per team per game (2021 to week 13 of 2026):

| Offensive touchdowns | Real | Before | Now |
|-------|------|------|------|
| Of 0-5 yards | 1.00 | 0.82 | 0.92 |
| Of 6-20 yards | 0.85 | 0.95 | 0.87 |
| Of 21-40 yards | 0.33 | 0.41 | 0.34 |
| Of 41 or more | 0.22 | 0.34 | 0.22 |
| Points | 22.6 | 23.2 | 22.2 |

Touchdowns now come in their real lengths, and each offence's form on the day supplies the swing instead (adding form to the old engine had made teams beat the line by 14+ points half again as often as they really do). Replaying every 2021-26 game ten times with its line, the upper tails that set fantasy ceilings, real against simulated before and now: teams scoring 35+ 11.1% against 10.5% and 11.1%; passing for 350+ yards 5.9% against 4.0% and 4.6%; three or more passing touchdowns 17.4% against 17.5% and 17.0%; four or more 5.2% against 4.5% and 4.3%; two or more rushing touchdowns 23.7% against 22.1% and 24.6%; three or more 7.2% against 6.1% and 6.8%. Teams beat the line by 14+ points 7.9% of the time in 2024-26 and fall 14+ short 4.8%; simulated, 6.6% and 5.9%, as form is symmetric. Fantasy points do not move on average, since every player is anchored to his projection; what changes is how a big day happens: less often one long touchdown, more often the whole offence playing well. A test fails if scoring ever swings more than 5% differently from real games, or if volume swings wider than real.

Links between offenses and the opposing defense were checked with both sides adjusted for the betting line and each player's season level: quarterback with the opposing defense -0.39 simulated against -0.34 real, lead running back -0.29 against -0.21, lead receiver -0.11 against -0.17. An earlier, cruder measure had suggested these were much too strong; they are not.

**Who takes over when a player leaves.** Teammates used to move against each other (lead receiver with second receiver -0.07, real +0.03) because a player who left mid-game had his targets spread over the other starters. How often players leave already matched real games (regulars playing under half their usual snaps: receivers 5.5% simulated, 5.8% real), but in real games (2019-2025 snap counts) a lead pass catcher who left early lost about 4.9 targets while backups gained 4.0 and the other regular starters nothing, and a lead running back lost about 10.7 touches, the second back gaining 5.1 and the backs below him 2.9. So a departing receiver's or tight end's work now goes to the next player below the regular starters (WR4, TE2), or to a backup off the slate, and a lead back's is split 64/36 between the next two backs. Targets of the two lead receivers now move together (+0.04 simulated, +0.07 real, from -0.03), and on the 2025 walk-forward the lead receiver with the second receiver went from -0.07 to -0.02 (real +0.08), with the tight end from -0.05 to -0.01 (real +0.04), and real scores above the simulated 99th percentile from 1.95% to 1.70%. Players are also found in the play-by-play data by their NFL player ID (attached from the latest weekly roster when it has been downloaded), so a player who changed teams keeps his usage and nicknames no longer lose it.

Known gaps: teammates still move together a little less than in real games, since receivers do not share good days; the two lead running backs move against each other a little too much (-0.09 against -0.03 over 2019-2025), since lead backs leave very early twice as often as in real games (under a quarter of their usual snaps: 3.2% against 1.6%); passing yardage still varies a little less than in real games (63.1 against 66.6 around the line), and four-touchdown passing games are a little rare (4.3% against 5.2%); and every play is independent given the situation.

## Scrimmage: the game simulator in development

Scrimmage (`src/scrimmage/`) is a new simulator, built as its own package, that plays games snap by snap with the real game clock, play clock, timeouts, two-minute drill, kneel-downs, spikes and overtime rules. The aim is a play-by-play that cannot be told from a real one. The usual weekly run builds a set on its slates beside the hybrid simulator's (above), and `ffsim simulate --engine scrimmage` plays a slate with it (below). The plan, the realism measures and progress so far are in `docs/simulator_plan.md`.

```
pip install -e ".[dev,sim]"
python -m scrimmage check        # replay the 2025-26 games and report how real the simulated ones look, and the known gaps
python -m scrimmage teams        # each team's habits (pass rates, no-huddle use, pace, fourth downs, two-point tries, shotgun, play-action, personnel, how its dropbacks end) and its strength on runs, third downs and plays per drive, real against simulated
```

Each team plays its own habits: how much it passes over the league in the same situation (on early downs, in the red zone, on third and fourth downs, and at the end of each half), how often it goes without a huddle, and how fast it snaps, huddled or not. How often it goes for it on fourth down and goes for two after a touchdown is its head coach's habit with that team: it lasts from season to season, does not follow the coach to another team, and is not inherited by the next coach. Each game it also draws a game plan that moves its pass rate, as real teams' pass rates move from game to game. It lines up as it does, too: how often it is in the shotgun, uses play-action and puts each personnel grouping on the field. Each snap picks its look first and then a real play of that look, since looks change how plays turn out (a play-action dropback gains about a yard more than another in the same situation). How its dropbacks end is a habit too: how often it is sacked, scrambles, throws at or behind the line and throws 20 yards or more. A dropback picks its ending among the real plays of its look, and then a play that ended that way. Its strength on runs is its own as well: how much better its runs turn out than the engine plays them from its betting line, and how much worse the runs against its defence. Each comes from where the team's real runs rank among the real runs the engine would draw for them, shrunk toward the league by how much teams really differ, and the line still sets how much each team scores. Play-action and personnel come from nflverse's FTN charting and participation data (`python scripts/fetch_nflverse.py 2021 2026 participation ftn`); a season not yet published plays the head coach's habits with the team from earlier seasons. `teams` replays each half of every 2021-26 season with the habits measured on the other half (a coach's fourth-down and two-point habits on all of the coach's other games with the team), and reports how much of each real team's lasting habits the simulated games reproduce.

### Scrimmage on a slate

```
ffsim simulate projections.csv --dk DKEntries.csv --engine scrimmage                  # the week found from the schedule
ffsim simulate projections.csv --dk DKEntries.csv --engine scrimmage --week 2026-15
ffsim simulate projections.csv --dk DKEntries.csv --engine scrimmage --plays 50000   # 50,000 slates all their own
ffsim replay                                                                           # every simulator against real finishes, week by week
ffsim verdict                                                                          # the rule that sets the usual weekly run's simulators, taken again
```

`--engine scrimmage` plays the slate's games snap by snap from earlier games only, as the walk-forward test plays a past week (below). It writes `simulation.npz` and `simulation_report.csv` as the other engines do, and each game's line, simulated points and chance of a home win beside the moneyline's in `simulation_games.csv`. It finds the week whose games hold the slate's in the nflverse schedule (`--week` names it; `python scripts/fetch_nflverse.py 2016 2026` keeps the schedule, rosters and play-by-play current), matches each player to their NFL player ID on the week's roster, and fits each player's share of the ball to their projection. The games put each team's total on its betting line, and only its ball moves between its players; each player's points are then scaled so their average is their projection (below). A player projected at 0 is out, and so is a back, receiver or tight end the projections leave off, whatever the week's roster says (the projections are the later word on who plays). A player the week's games can't place takes the default simulator's draws, and the run names them; one no roster has yet plays as a player with no games behind them. The games are played in batches on every core (`--workers`). Each game is played 25,000 times and its plays dealt out into the slates (`--plays`): a slate's games are played independently, so each slate takes one play of each game. On 13 December's slate, 50,000 slates dealt from 25,000 plays moved the grades of the same lineups, and the portfolio picked, no further from those on 50,000 slates of their own than a second run of 50,000 did. The report adds each player's 99th percentile, Scrimmage's own average before the share fit (`scrimmage_start`) and as the games played (`scrimmage_own`), and what drew them. On 13 December's slate (12 games) 50,000 slates took 5.7 minutes on the 4-core cloud machine, 1.8 of them readying the season, with 2.7 GB at the peak. A second run in the same process reuses the season, and the share fit too when `--fit-seed` is the first run's seed: it took 3.5 minutes. `ffsim week` builds a set on its slates and grades it on fresh ones, the second run on the first's season and share fit. `ffsim lineups`, `grade` and `ask` take its `simulation.npz` as they take the others'. `ffsim live` plays what is left of the games with the default simulator, whichever simulator the lineups were picked on (Scrimmage can't take up a game part-way through).

**Scrimmage's points sit on the projections.** The games put a team's points on its betting line, and a projections file can put the same team's players well above or below that. On 27 December 2026 (8 games; the lines had moved by a point at most in the three days before) the games' own averages for a team's listed players ran from 8.0 points above the file's (Las Vegas, +8%; Atlanta +6.0, Pittsburgh +5.3) to 7.8 below (Kansas City; San Francisco -6.9), and 31% of the players projected 8 points or more were over a point from their projection. Las Vegas sat 7.9 to 8.6 points above the file in each of that week's builds, on three versions of the file. Left there, a portfolio picked on Scrimmage's slates is picked for those gaps: the more the games rated a player above the file, the more of him the set held (correlation 0.56 over the 74 players projected 8 or more), and its grade came from the gaps and nothing else:

| 150 lineups, expected ROI on 50,000 fresh slates | Hybrid slates | Scrimmage slates as played | Scrimmage slates at the file's level |
|-|-:|-:|-:|
| Set picked on Scrimmage's slates as played | +2% | +149% | +4% |
| Set picked on the hybrid's slates | +34% | +22% | +37% |

At the file's level the two simulators agree on both sets to within 3 points. Whether the line or the file has a team's level right, these weeks can't say: players' accuracy measured the same either way on the weeks with a projections file (CRPS 2.862 against 2.867 ± 0.009, `docs/simulator_plan.md`, phase 9 step 6). So each player's points are scaled by projection over the games' average (`scrimmage_engine.level_on_projections`): who scores with whom is unchanged, each player's range keeps its proportion to their average, and the weekly run's two simulators grade lineups at one level and differ only in how players score together. The run prints where the games' own averages sat against the file by team, and `simulation_report.csv` keeps them player by player (`scrimmage_own`): a team the line rates well above the file is worth knowing about, as a bet to make on purpose. `"scrimmage_level": "games"` in a config file leaves the points as played. The walk-forward test and the figures in `docs/simulator_plan.md` are of the games as played; `ffsim replay`'s figures below were measured before this.

`ffsim replay` tests every simulator on how lineups really finished. For each played week with ETR's projections kept in `data/raw/projections`, each simulator simulates the slate from what was known before the week (quarterback links and team spreads from earlier games, the hybrid's profile fitted on earlier seasons, Scrimmage from earlier games). Each then grades two sets of lineups as `ffsim grade` does: a sample of the contest's real lineups where its final standings are in `data/raw/contests` (your own entries left out), and lineups drawn from the weekly run's field, each finishing where its real points place it among another drawn field. It reports how each simulator's top fifth and top 2% of lineups finished (top-1% rate and ROI), the log score of its top-1% and cash chances over every lineup against a constant chance, and where two simulators disagree, with standard errors from the differences between weeks. A week takes 10-12 minutes at 20,000 slates and 20,000 lineups of each set; weeks already replayed are kept in `out/replay` and not redone.

On weeks 10 to 15 of 2026 (drawn lineups) and the real lineups of 6 and 13 December, replayed on 22 December after the opponent field's refit, only Scrimmage's top-1% chances beat giving every lineup the week's real rate over the weeks, and not beyond noise (by 0.42 ± 0.71, x1000; the hybrid's fell short by 0.14 and the default's by 0.45). Scrimmage's top fifth of the drawn lineups finished in the top 1% 1.25% of the time, against 0.88% for the default's, 0.99% for the hybrid's and 1.04% for all. Of the real lineups, its top fifth finished there 1.27% of the time over the two weeks, against 0.96% for the default's, 1.14% for the hybrid's and 1.05% for all. Where Scrimmage and the default disagreed, the drawn lineups only Scrimmage rated in its top fifth finished in the top 1% 1.39% of the time, against 0.71% for those only the default did (on the real lineups 1.38% against 0.77%). Scrimmage's log score beat the default's in all six weeks and the hybrid's in four. Each week played adds one, and the standings of 20 December and of November would add real lineups.

`ffsim verdict` takes phase 7's rule (`docs/simulator_plan.md`), fixed before the test, on the replays in `out/replay` and the walk-forward on ETR's weeks in `out/wf_etr` (`ffsim walkforward --seasons 2026 --weeks 10 15 --engines default hybrid scrimmage --projections data/raw/projections --qb-links --team-spread --out out/wf_etr`). Scrimmage joins the usual weekly run if its top-1% log score, averaged over the replayed weeks, is no more than one standard error below the better of the default and hybrid simulators', and its players' 99th percentiles score best in the walk-forward (the quantile score: a real score above the 99th costs 0.99 a point, one below it 0.01, so lower is better). A current simulator leaves the usual run if Scrimmage beats its log score by more than two standard errors. A week replayed with real and drawn lineups counts once, as their average. Taken on weeks 10 to 14 and 6 December's real lineups, Scrimmage's log score was 0.03 ± 0.25 (x1000) below the hybrid's and 0.28 ± 0.24 above the default's, and its 99th percentiles scored 0.237, against 0.278 for the hybrid and 0.314 for the default (1,259 player-games). So Scrimmage joined, and neither left. Taken again with 13 December's final standings, Scrimmage was level with the hybrid (0.00 ± 0.25) and 0.26 ± 0.24 above the default: the same verdict. Taken a third time on 22 December, on weeks 10 to 15 with the opponent field refitted and Scrimmage as phases 8 and 9 left it, Scrimmage's log score was 0.55 ± 0.38 above the hybrid's and 0.87 ± 0.27 above the default's, 3.2 standard errors, and its 99th percentiles scored 0.217, against 0.264 for the hybrid and 0.297 for the default (1,518 player-games). So Scrimmage stayed and the default simulator left: the usual run is now the hybrid and Scrimmage. It is taken again as standings and played weeks come in, and saved in `out/replay/verdict.txt`.

## Testing the simulators on past weeks

```
python scripts/fetch_nflverse.py 2016 2026          # ten seasons of public nflverse data into data/raw/ (about 1 GB)
ffsim walkforward --seasons 2019 2025 --out out/walkforward
ffsim walkforward --report-only --out out/walkforward
```

Each past week is rebuilt as a slate from earlier games only (`history.py`): every quarterback (the one who started), running back, receiver, tight end and defence, projected from a recency-weighted average of his DraftKings points scaled by his team's implied total. How strongly points follow the implied total, the overall level and how far real scores land from a projection (the floor and ceiling) are all measured from the three seasons before. Both simulators get the same slate; the play-by-play one also sees only play-by-play data from before the week. Then each player's real score, pairs of players and stacks are compared with the simulated ranges. A week takes about two minutes (mostly the play-by-play simulator); seven seasons take about 40 minutes per season, and seasons can run in parallel into separate folders (`--also` combines them in the report).

The projections are simple on purpose, and the same for both simulators, so this measures what a simulator adds: how wide each player's range is, how heavy its tails are, and how players move together. Without ETR's floors and ceilings, the default simulator here gets floors and ceilings measured from history, which is the best case for it.

Results, 2019-2025 (124 weeks, 39,507 player-games):

| | Ideal | Default | Play-by-play |
|---|---|---|---|
| Real score above the simulated 99th percentile | 1% | 1.8% | 2.0% |
| Above the 90th / below the 10th | 10% / 10% | 9.8% / 8.5% | 12.5% / 10.4% |
| Quarterbacks above the 90th / below the 10th | 10% / 10% | 11.3% / 6.8% | 19.3% / 12.3% |
| Quarterback, his top receiver and his second receiver above the stack's 99th | 1% | 1.4% | 2.0% |

| How players move together (normal scale) | Real | Default | Play-by-play |
|---|---|---|---|
| Quarterback with his top receiver | 0.32 | 0.39 | 0.37 |
| Top receiver with second receiver | 0.03 | 0.03 | -0.07 |
| Quarterback with the opposing defence | -0.38 | -0.29 | -0.39 |
| Top receiver with the opposing defence | -0.15 | -0.19 | -0.09 |
| Quarterback with the opposing quarterback | 0.16 | 0.18 | 0.18 |

The real figures are measured across about 3,600 games each (±0.03). Every finding above holds in each of the seven seasons on its own: both simulators' tails are too thin (top-1% outcomes 1.5-2.2% of the time in every season); the play-by-play quarterback range is too narrow in every season; the default simulator links a quarterback and his top receiver too tightly in six of seven and a quarterback and the opposing defence too loosely in six of seven; the play-by-play simulator makes receivers on the same team compete too much and links them too loosely to the opposing defence.

### The hybrid simulator

```
ffsim fit-hybrid                                                     # fit the profile to every past week (needs the nflverse data)
ffsim simulate projections.csv --dk DKEntries.csv --engine hybrid   # uses data/fitted/hybrid_profile.json
ffsim week projections.csv --entries DKEntries.csv                  # the hybrid and Scrimmage side by side (the usual run)
```

A third simulator (`hybrid.py`) keeps each player's projected mean, floor and ceiling but takes everything else from real games. ETR's floor and ceiling behave like the 10th and 90th percentiles (on the 15-29 November 2026 slates, 11% of 432 real scores landed below the floor and 8% above the ceiling), so the hybrid keeps them there and fills in the rest of the range, above all past the ceiling, with where real players landed relative to their own floor and ceiling, by position and projection level (six levels per position, each player's shape blended between the two nearest, so there is no jump at a level's edge; with three broad levels, quarterbacks projected under 8, mostly backups whose history said little about them, set the tail for every quarterback under 14.9, and Kedon Slovis at 14.3 got a 99th percentile of 41 points where QBs projected 13-15.5 really reach about 2.5 times their projection). The rebuilt past weeks also project a quarterback from the games he started: counting relief appearances gave backups tiny averages and then starters' scores, so 236 quarterback games carried projections under 8 and made low projections look far more volatile than ETR's projections for starters are (8 such games now). Every quarterback on the 6 December slate now has a 99th percentile 2.0-2.2 times his projection (Slovis 30.5; Kyle McCord, projected 9.3, 2.6 times, in line with weak starters' history), against 1.9-2.1 in the default simulator; on the walk-forward test quarterbacks at each projection level land above it 0.73%, 1.14% and 0.90% of the time. Players are linked by correlations measured from real games for each pair of roles (QB with WR1, RB1 with the opposing defence, the two WR1s in a game...), not a hand-set table; pairs seen in fewer than 300 games use the figure for their two positions. The profile in `data/fitted/hybrid_profile.json` is fitted on 2,537 games from 2017 to week 12 of 2026; refit it with `ffsim fit-hybrid` as weeks are played.

On the walk-forward test (profiles fitted only on seasons before the one tested):

| | Ideal | Default | Play-by-play | Hybrid |
|---|---|---|---|---|
| Real score above the simulated 99th percentile | 1% | 1.8% | 2.0% | 1.03% |
| Above the 99.9th | 0.1% | 0.54% | 0.44% | 0.14% |
| Stacks above the 99th | 1% | 1.3% | 1.8% | 0.97% |
| Average correlation error, 17 role pairs | 0 | 0.037 | 0.031 | 0.022 |

On a real slate (29 November) it keeps ETR's floors and ceilings within about a point and raises each player's 99th percentile by 4-12% by position.

The contest replays do not yet back it up. Grading about 20,000 real Flea Flicker lineups from each of 8, 15, 22 and 29 November (each week's profile fitted only on earlier games), the fifth of lineups the hybrid rated best finished in the top 1% 0.95%, 0.93%, 0.58% and 0.88% of the time, against 1.03%, 1.31%, 0.70% and 0.96% for the default simulator. The two agree on most lineups (rank correlation 0.73); where they disagree, lineups only the default liked finished top 1% 1.07% of the time and lineups only the hybrid liked 0.69%, with slightly lower projections (137.9 against 138.8). Four slates cannot settle this, since lineups in the same week win or lose together, so the weekly default is unchanged; running both each week (the usual `ffsim week`) and adding each contest to the replays will.

Swapping one half at a time shows which part costs it. Top-1% finishes among each version's top fifth, over the four weeks: default 1.00%, hybrid ranges with the default's links 0.97%, the default's ranges with hybrid links 0.87%, full hybrid 0.83%. So the ranges are not the problem (low-projected players' upside is, if anything, still too small: on the four ETR slates the lowest-projected third beat the hybrid's 99th percentile 4.3% of the time); the measured links are. They are measured over all outcomes, but real pairs move together more in their upper tails, where tournaments pay. The correlation that reproduces how often both players land above their 90th percentile is 0.36 for a quarterback and his top receiver (0.44 at the 97th) against 0.32 overall, 0.33 for a quarterback and tight end against 0.25, 0.23 for the two quarterbacks against 0.17, and 0.14 for the two lead receivers in a game against 0.03. The default's hand-set table (0.42, 0.32, 0.20, 0.08) sits close to those upper-tail figures, which is likely why it ranks stacks better.

So the hybrid now links players by how often they boom together: for each pair of roles, the correlation that reproduces how often both land above their 85th-95th percentiles (around the 90th, where a projection's ceiling sits), fitted from history like everything else (quarterback and top receiver 0.42, tight end 0.34, the two quarterbacks 0.33, the two lead receivers in a game 0.09). The all-games figures stay in the profile (`links: "all"`).

Each outcome is ranked within its role before the links are measured. At first it was ranked among everyone at its position and projection level, and the roles did not reach the upper percentiles equally often: lead backs landed above the 85th-95th 12.9% of the time, top tight ends 12.1%, third backs 6.5% and fourth receivers 7.6%, where 10% is fair. The rebuilt projections cause it. They miss some changes of role, so a team's lead back projected under 8 points beat his simulated 90th percentile a third of the time, while lead backs projected 11 or more were on the mark (9-11%). A link measured from how often two players both land up there then came out too high for every pair with a lead back in it, and far too low for deep players (two third backs on a team -0.45). Upper-tail links ranked the old way and within role, 2017 to week 15 of 2026:

| Pair | Before | Now | Over all games |
|---|---|---|---|
| Quarterback and the opposing lead back | +0.22 | +0.13 | +0.03 |
| Lead back and the opposing top receiver | +0.20 | +0.10 | +0.01 |
| The two lead backs | +0.15 | -0.02 | -0.02 |
| Lead back and his own quarterback | +0.17 | +0.08 | +0.10 |
| Lead back and his own top receiver | +0.11 | -0.01 | +0.01 |
| Lead back and his own second receiver | +0.08 | -0.08 | -0.04 |
| Lead back and his own tight end | +0.16 | -0.03 | -0.01 |
| Quarterback and his tight end | +0.39 | +0.34 | +0.27 |
| Quarterback and his top receiver | +0.42 | +0.42 | +0.35 |

Two patches the old links needed went with them. The lead back's links to his own quarterback and pass catchers had been taken from all games, because the boom-time ones overstated a whole offence booming at once (real stacks of quarterback, lead back and pass catchers beat the 99th percentile 0.64-0.81% of the time, and in the four Flea Flickers of November 2026 field lineups with a quarterback, two pass catchers and his own lead back finished top 1% 21 times against about 40 predicted); measured within role those links are at or below zero by themselves. And game stacks with an opposing back had looked right (real stacks beat the 99th percentile 0.97% of the time) only because the lead backs the rebuilt projections had missed pulled the count up: with lead backs projected 11 or more, those stacks beat the old links' 99th percentile 0.72% of the time.

On the walk-forward test (2019-2025, each season's links fitted on earlier seasons, lead backs projected 11 or more), real stacks above their simulated 90th, 95th and 99th percentiles, where 10 / 5 / 1 is ideal:

| Stacks | Before | Now |
|---|---|---|
| With an opposing lead back (seven kinds, three to six players) | 8.1 / 3.4 / 0.72 | 9.2 / 4.1 / 0.99 |
| With the quarterback's own lead back (seven kinds) | 9.2 / 4.0 / 0.61 | 9.7 / 4.4 / 0.72 |
| Passing stacks without a lead back (nine kinds) | 9.8 / 4.6 / 0.92 | 10.2 / 4.9 / 1.06 |

Stacks with the quarterback's own back are still simulated a little too wide at the very top: links between pairs cannot make a back fade only when his own receivers boom (see "Running backs' own links to their quarterbacks"). How many big game stacks a portfolio should hold is a separate matter (see "How the portfolio is built").

On the four contest replays, top-1% finishes among each version's top fifth of real lineups:

| | 8 Nov | 15 Nov | 22 Nov | 29 Nov | Four weeks |
|---|---|---|---|---|---|
| Default | 1.03% | 1.31% | 0.70% | 0.96% | 1.00% |
| Hybrid, boom-time links | 1.05% | 1.41% | 0.33% | 1.03% | 0.95% |
| Hybrid, all-games links | 0.95% | 0.93% | 0.58% | 0.88% | 0.83% |

It beats the default in three weeks of four and loses the week the chalk hit (22 November, when the fifth of lineups with the highest projections finished top 1% 3.4% of the time). It is the more contrarian of the two: lineups only it rated in its top fifth averaged 162% ownership and 136.8 projected points, against 173% and 139.3 for lineups only the default rated there. Four weeks cannot separate them; the weekly default is unchanged until more contests are in.

### Quarterback-specific links

Both simulators link a quarterback to his receivers by role, the same for every quarterback. Real quarterbacks differ. Josh Allen scored 31% of his DraftKings points running (twice the league's share). Since 2024 his points have moved with his top three pass catchers' combined points by 0.33, 28th of 30 starters (median 0.57). In his 30-point games those three averaged 30.5, against 28.7 when he scored 20-30, and none of his pass catchers scored 30 in 2025-26. The simulators had them average about 45 in his 30-point games.

`qblinks.py` measures this for every quarterback from his last 40 starts. It compares his points with the combined points of his team's top three pass catchers by earlier targets, which is the triple a player would stack. It then pulls each quarterback toward typical by how little his starts can tell. How far quarterbacks really differ beyond chance is measured from all of them at once, so a quarterback with few starts, or a season where they barely differ, stays near 1. The result is a factor on his links to his own wide receivers and tight ends. For 6 December 2026: Allen 0.80, McCarthy 0.82, Daniels 0.84, Purdy 0.90; Love and Burrow 1.19, Young 1.17, Mayfield 1.15, Cousins 1.14, Goff 1.13. Lamar Jackson is 0.77 and Kyler Murray 0.79. Rushing quarterbacks fill the bottom.

On the walk-forward test (2019-2025, each factor from starts before the week), quarterbacks rated weak beforehand (below 0.95, 250 quarterback-weeks) really moved with their own wide receivers and tight ends by 0.27. Typical ones moved by 0.30, and strong ones (above 1.05, 285) by 0.39. The standard links give every group 0.34-0.35 in the default and 0.38 in the hybrid. With the factors, the default gives 0.31, 0.34 and 0.39, and the fit of those pairs improves in both simulators (log-likelihood +2.6 for the default, +3.0 for the hybrid, with nothing fitted to the test weeks). The effect on stack tails is small: for weak quarterbacks, QB + WR1 + WR2 + WR3 beat the hybrid's 90th percentile 6.9% of the time before and 8.4% after (ideal 10%). Strong quarterbacks' stacks still beat their 90th percentile 12-14% of the time, but their receivers do the same on their own, so that comes from the test's simple projections, not the links. In 2019-2020 the factors are close to 1 for everyone: two or three seasons of starts cannot yet separate quarterbacks beyond chance.

### Running backs' own links to their quarterbacks

Pairing a quarterback with his own running back is not a stack in the way a receiver is, and how much the back shares depends on how he scores. Over 2016-2025 a lead back's rushing points did not move with his quarterback's passing points at all (correlation 0.00), and his big rushing days came less often on his quarterback's big passing days (a top-15% rushing day 10% of the time, against 17% on the quarterback's middling days). What he gains on those days he gains by catching passes. So a back's whole score moves with his quarterback's by an amount that depends on his catch share:

| Lead back's share of points from catches | Real link to his quarterback, 2019-2025 | One link for every back | His own link (`rblinks.py`) |
|---|---|---|---|
| under 25% | +0.02 | +0.09 | +0.05 |
| 25-40% | +0.09 | +0.09 | +0.07 |
| 40-55% | +0.13 | +0.09 | +0.10 |
| over 55% | +0.15 | +0.09 | +0.14 |

`rblinks.py` fits the relation from every earlier game on hand (0.00 + 0.22 x catch share over 5,558 team-games to week 15 of 2026, the slope shrunk for its uncertainty) and gives each team's lead back his own link in the default and hybrid simulators, from his catch share over his last twelve games. For 27 December 2026: Jeanty (72% from catches) +0.07 on the typical link, McCaffrey +0.03, Pollard -0.02, Henry -0.04, Tucker -0.07. The table is from 3,652 team-games simulated with only earlier games fitted (`ffsim walkforward --rb-links`). The gain in how well real pairs of scores are predicted is in the right direction and small, no more than chance could give in seven seasons. For comparison a quarterback and his top receiver are linked at +0.36, so even a pass-catching back is under half a receiver.

In the hybrid the typical lead back's link to his quarterback is +0.08 (the upper-tail figure) and each back's shift is added to it, so a back who seldom catches passes sits at about zero. A quarterback and a lead back projected 11 or more together beat their simulated 99th percentile in 0.8% of real team-games. Scrimmage needs no correction: it plays each back's targets and carries, and across its simulated slates of 20 and 27 December 2026 its links rose with catch share the same way (0.02 + 0.17 x catch share over 38 lead backs).

That is the pair alone. With the quarterback's pass catchers in the lineup as well, as nearly every lineup has them, the picture changes. The table counts how often a lead back had a top-10% day (by chance 10%), in two separate measures of the same seasons:

| The quarterback has a top-10% day and... | Own back: past games | Scrimmage | Hybrid | Opposing back: past games | Scrimmage | Hybrid |
|---|---|---|---|---|---|---|
| nothing else is known | 10-12% | 11% | 12% | 13% | 13% | 14% |
| none of his top three pass catchers does | 14-16% | 14% | 13% | 13% | 12% | 14% |
| at least one of them does | 6.5-10% | 9% | 11% | 12-13% | 14% | 15% |
| two or more of them do | 3-5.5% | 6% | 9.5% | 14-15% | 16.5% | 15% |

When the passing game is what hits, the back is the one left out: with two pass catchers booming he booms a third to a half as often as a back from another game would. A quarterback, his top receiver and his own lead back all had top-10% days in 0.21% of team-games, against 0.29% with a back from another game and 0.48% with the opposing lead back. Scrimmage, which plays the targets and carries, comes closest. The hybrid links players pair by pair, and no set of such links makes a back fade only when his own receivers boom; with its links measured within role it has the back and his own pass catchers moving slightly against each other in the upper tail, which takes it part of the way (9.5% where it had 11%), and it no longer overrates the opposing back (15% where it had 26%). The simulators' figures are for the 27 December 2026 slate.

What a lineup needs is the four players' combined score, not all four booming at once. How often a quarterback, his two top receivers and a lead back together beat the mark that the same four reach 10%, 5% and 1% of the time when the back has nothing to do with them (1.00 means the back makes no difference):

| | Past games 2016-2025 | Scrimmage | Hybrid | Hybrid before |
|---|---|---|---|---|
| With his own lead back | 1.04 / 1.00 / 0.83 | 0.99 / 0.95 / 0.84 | 0.99 / 0.99 / 0.98 | 1.03 / 1.04 / 1.07 |
| With the opposing lead back | 1.06 / 1.07 / 1.26 | 1.03 / 1.08 / 1.26 | 1.08 / 1.12 / 1.27 | 1.19 / 1.30 / 1.67 |

Past games are 4,684 team-games, and their 1% figures could be 0.15 either way. So where tournaments are won, his own back costs a double stack somewhere between nothing and a fifth of its chance, and the opposing back adds about a quarter. Both simulators carry that, Scrimmage the own-back side more fully.

Because the simulators carry it, a ban adds nothing they do not already weigh. On 27 December 2026 Scrimmage's portfolio built with `own_back_with_two_catchers` at zero graded +71% on 100,000 fresh slates, against +82% for the one built without the limit, which held 15 such lineups in 150.

Real contests cannot settle it. Lineups with a quarterback and his own back reached the top 1% 0.7 times as often as the rest on 6 December 2026 and 1.5 times as often on 13 December: with a handful of slates, which back happened to score decides.

How often a portfolio pairs a quarterback with his own back is left to the grading rather than capped, and two limits can be switched on (`candidates.shape_limits`): `own_back`, and `own_back_with_two_catchers` for the construction the table flags. The build report shows the rate beside what the set's exposures alone would give: a back in 60% of the lineups lands beside his own quarterback in about 60% of that quarterback's lineups with no preference at all.

### Team spread

A lineup with five players from one offence (on 6 December, Jordan Love, Matthew Golden, Christian Watson, Tucker Kraft and Josh Jacobs) needs that offence to have a huge game. How huge, and how often real offences have one, can be measured. In the hybrid simulation, that lineup reaches the top 1% when the five score a median 127 DraftKings points. Since 2019, a team's quarterback, lead back, top two receivers and top tight end scored 127+ in 20 of 3,351 games. Those teams scored 30 to 53 points (median 41).

What the simulators had wrong was how a team's spread depends on its strength. Across every regular-season game from 2016 to 2025 (5,278 team-games), a team's DraftKings total varied around what its betting line implied by nearly the same amount for every kind of offence: a standard deviation of 22.3 points for teams expected to total 72, and 23.8 for teams expected to total 107. Every season shows it (the stronger and weaker halves of each week within 3 points), and so does 2026 so far (23.0 and 22.8 over 358 games). Both simulators instead spread a team in proportion to its projection: on 6 December the default had Miami (10.5 implied points) at 15 and Detroit (29) at 29. So a strong offence's big games were too big and a weak offence's too small. As a multiple of its expected total, a real team's 99th-percentile game is 1.77 at about 17 implied points and 1.58 at about 29; the simulators had 1.64-1.79 for every team.

`teamspread.py` fits that curve from past games (sd = 23.2 x (expected total / 90) ^ 0.23) and shares each slate's spread between its teams to match it. Each team's slates are drawn in or spread out around its average total, the change is shared among its players in proportion to what each scored in that slate, and each player's average is put back on his projection. The slate keeps its overall spread. How widely teams vary overall depends on how sharp the projections are, which past betting lines cannot say. Pulling every team to the betting-line spread was tried first and made the walk-forward test's stacks far too narrow (its projections are less sharp than the market's).

Results:

- Walk-forward test (2019-2025, curve fitted on earlier seasons, teams grouped by implied total): over 13 stacks and 4 groups, the counts beyond the simulated 90th, 95th and 99th percentiles fit better for the default (chi-square 196 to 171, about 156 if perfect) and the same for the hybrid (151 to 157), which was already right. Single players and pairs are unchanged. For example, the default's QB + RB1 + WR1 + WR2 + TE1 stacks of teams implied below 19.5 beat its 90th/95th/99th percentiles 87/47/15 times before and 77/41/12 after (expected 75/38/8). Those implied 25.5 or more went from 61/29/5 to 69/33/7 (expected 73/36/7). Grouped instead by the test's own projections, strong offences looked far more overrated, but that is the test's projections being too extreme: offences it projected strongest scored 3% below them, the weakest 11% above.
- The four November Flea Flickers (79,000 real lineups, each lineup's chance of a top-1% finish measured against the real field's own scores in each simulated slate): slightly worse in three weeks of four for both simulators (log score 0.0003 per lineup). Those four slates are 78 team-games, in which stronger offences did vary more than weaker ones (sd 26 against 17), unlike the 358 games of 2026 as a whole. No lineup with five or more from one team finished top 1% (about 4 expected), but half of that expectation came from three teams.
- 6 December: Detroit is drawn in by 0.83 (default) and 0.87 (hybrid), Green Bay by 0.87 and 0.92; Miami is spread out by 1.34 and 1.19. The chance that the Packers' five score 140+ falls from 1.1% to 0.6% (default) and 0.8% (hybrid), and the lineup above finishes top 1% in 2.1% of hybrid slates instead of 2.5%.

`ids.py` matches slate names to the NFL's player IDs, which the play-by-play data uses. On the 15, 22 and 29 November slates it matched all 452 players projected 3+; the play-by-play simulator's name keys (initial and surname within a team) missed six who had plays that season (players who changed teams, and Bam Knight, listed under his given name) and one key was ambiguous (B.Robinson at Atlanta).

## Historical results

`python scripts/fetch_rotoguru.py 2017 2025` downloads weekly DraftKings points and salaries per player from RotoGuru into `data/history/dk_results.csv`, for fitting correlations and outcome shapes. It has not been run against the live site: the site is plain HTTP, which the cloud session that wrote it cannot reach.

## Tests

```
pytest
```

## Not built yet

- Fetching projections on a schedule and reporting changes automatically.
- Showdown slates and FanDuel.

## Layout

| Path             | Contents                                   |
|------------------|--------------------------------------------|
| `src/ffsim/`     | The tools                                  |
| `src/scrimmage/` | The game simulator in development          |
| `contests/`      | Contest definitions                        |
| `data/`          | Projections; `data/raw/` is not committed  |
| `notes/`         | Strategy and league notes                  |
| `docs/`          | Plans                                      |
| `tests/`         | Automated tests                            |
