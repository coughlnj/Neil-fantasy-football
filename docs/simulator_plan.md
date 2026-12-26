# Scrimmage, the game simulator: plan and progress

## The goal

A simulator that plays an NFL game snap by snap, with the game clock, play clock,
timeouts, play calling by situation and by team, and who gets the ball. Its
play-by-play should be impossible to tell from a real one, and its outcomes, for
teams and for players, should be realistic. It should use every public input we can
get: betting lines, player props, and ETR's mean, floor and ceiling projections.

## Where it lives

Scrimmage (`src/scrimmage/`) is a separate package in this repository. `ffsim` will use it, and
`scrimmage` never imports `ffsim`.

It stays in this repository for now because it shares the play-by-play download and
the test setup, and its first user is the weekly slate run. While the interfaces are
still changing, one repository means one change instead of two that have to be
coordinated. Because the dependency runs one way, the package can be split out with
its history (`git subtree split --prefix=src/scrimmage`) whenever it is worth having on
its own.

## How "can't tell the difference" is measured

```
pip install -e ".[dev,sim]"
python -m scrimmage check                    # each half of 2025-26 played by a fit without it,
                                             # then the report (about 12 minutes; phase 9)
python -m scrimmage check --in-sample        # as before phase 9: one fit on every season
                                             # (about 6 minutes)
python -m scrimmage teams                    # team habits, real against simulated (about 3 minutes)
python -m scrimmage players                  # players by role (about 4 minutes)
python -m scrimmage players --seed 0 1 2 3   # the same over four seeds, with how players' points
                                             # move together (phase 8; about 12 minutes)
python -m scrimmage describe --out out/describe
                                             # the play-by-play's text and files, real against simulated
                                             # (about 10 minutes; the files in out/describe/pbp)
ffsim walkforward --seasons 2023 2025 --engines default hybrid scrimmage --out out/wf
                                             # slates on past weeks (phase 4; about 80 minutes a season)
ffsim walkforward --seasons 2026 --weeks 10 15 --engines default hybrid scrimmage \
    --projections data/raw/projections --qb-links --team-spread --out out/wf_etr
                                             # ETR's real slates, once played (phase 4 step 4;
                                             # about 2½ minutes a week)
ffsim field-check data/raw/contests/2026-12-06_198386147.csv
                                             # the opponent field against a real contest's
                                             # (phase 6; 15-20 minutes a week)
ffsim field-check --ownership-only data/raw/contests/*.csv
                                             # ETR's ownership misses on every week, and the
                                             # shaking fitted to them (phase 6 step 2)
ffsim replay --out out/replay                # every simulator's grades against real finishes, on
                                             # every played week with ETR's projections (phase 7;
                                             # 10-12 minutes a week)
ffsim verdict                                # phase 7's rule on the replays and ETR's slates:
                                             # which simulators the usual weekly run keeps
pytest tests/test_scrimmage.py               # rules every simulated game must obey
pytest tests/test_players.py                 # the player layer and the players measure
pytest tests/test_slates.py                  # slates: the week's players, from earlier games only
pytest tests/test_describe.py                # descriptions: read and written back in the official style
pytest tests/test_playbyplay.py              # play-by-play files: written in nflverse's columns, read back
pytest tests/test_fieldcheck.py              # the field check: real fields read onto their slates
pytest tests/test_replay.py                  # Scrimmage on a slate, and the contest replays
```

`check` fits the models and replays every 2025–26 regular-season game twice, each
with its betting line and each team's habits (pass rates by situation, no-huddle use and
pace, how it lines up: shotgun, play-action and personnel, how its dropbacks end, and its
head coach's fourth-down and two-point habits). It then trains a classifier
(gradient-boosted trees, 5-fold cross-validation, each game's drives or plays kept in one
fold) to tell real from simulated at three levels:

- **Games.** Plays, pass rate, yards per play, points, margin, drives, three-and-outs,
  punts, turnovers, sacks, penalties, fourth-down tries, timeouts (and when they were
  called), spikes, kneel-downs, snaps in the last two minutes, seconds per play,
  overtime.
- **Drives.** How each started and ended, plays, yards, first downs, seconds used.
- **Single plays.** Situation, play type, yards, the clock before and after, how the
  clock stood at the snap, and time used.

The score is the AUC: 0.5 means the classifier cannot tell, and real against real
lands at about 0.48. Until phase 2 step 5 the folds split drives and plays at random, so
the classifier was tested on games it had seen part of and could tell them by their own
run of scores and clock: one simulated replay of 2025–26 against another scored 0.55 at
the play level, and 0.50 with each game kept in one fold. On the same real and simulated
games, plays score 0.61 kept whole against 0.63 split at random, and drives 0.585
against 0.588. In the progress table below, the rows before phase 2 step 5 were split at
random. The command also prints real and simulated means and spreads
side by side, which features give the simulation away, and the known gaps below,
real against simulated (`scrimmage/gaps.py`).

`teams` checks that each team plays like itself (phase 2, `scrimmage/tendencies.py`). One
season of a team's games mixes its habits with chance, so each 2021–26 season is split
into even and odd weeks. A lasting habit is what carries over from one half to the
other: across teams, the covariance of their figures in the two halves, each against
the rest of the league that season. Each half is replayed twice, with every team's
habits measured on the other half, and compared with the real games of the same half.
A head coach's fourth-down and two-point habits with the team last from season to
season, and half a season shows too few calls, so those are measured on all of the
coach's other games with the team. For each habit the command prints:

- how much real and simulated teams' lasting habits differ (sd);
- the reliability of half a season: the share of the spread between teams in one half
  that the other half predicts;
- the share of each real team's lasting habit that its simulated games reproduce (1:
  all of it, 0: none);
- the calibration slope of real figures on simulated ones: 1 when habits are played at
  the right strength for the evidence, above 1 when too timidly.

Read the share with the slope: playing habits harder reproduces more of them but pushes
the slope below 1. A habit taken from the other half's figure and shrunk by the right
amount reproduces the reliability at a slope of 1; one measured on more plays than the
figure counts can do better. The command also prints how the two teams in a game move
together (gap 3).

`players` compares the players (phase 3, `scrimmage/roles.py`): every 2021–26 regular-season
game with a line is replayed as in `teams`, with the players who took an offensive snap in it,
and their DraftKings points, box-score lines, correlations and shares of the ball in each
situation are compared by role, real against simulated (see phase 3).

`ffsim walkforward` tests the simulators as a slate uses them (phase 4, `ffsim/walkforward.py`):
each past week is rebuilt as a slate from earlier games only (`ffsim/history.py`), or with
`--projections` taken from the real projections kept for it (phase 4 step 4), and played
by each engine, Scrimmage with the week's players and nothing from the week or after it
(`scrimmage/slates.py`). Each player's real points, pairs of players and stacks are set
against their simulated ranges, and each game's simulated chance of a home win against the
moneyline's (see phase 4).

`describe` reads the games as text (phase 5, `scrimmage/describe.py`): every event of the
2025–26 regular-season games, real and replayed twice with their players as in `players`, is
written in the official play-by-play's style, players' names included, and a text classifier
tells real from simulated, by kind of event and by whole drives (see phase 5). It also sets
the defenders' lines the texts credit by role against real ones, counts each game's own rows
and notes (timeouts, injuries, replay reviews and challenges, linemen reporting as eligible),
and how often each play starts where the texts before it left the ball. Last, it writes the
simulated games as play-by-play files in nflverse's columns and reads them back as real games
are read (phase 5 step 5). It sets the log read back against the engine's, column by column,
and runs `check`'s game, drive and play classifiers on both.

`ffsim field-check` checks the other half of a contest, the opponents (phase 6,
`ffsim/fieldcheck.py`). It reads a contest's real lineups from the standings DraftKings lets
entrants download, and builds the field as the weekly run does from the projections at lock,
and again from the real ownership. It compares ETR's projected ownership with the real one,
beside the shaken versions the weekly run grades against, and how lineups are built and how
well (against the slate's best lineup), by kind of entrant, and how each entrant's lineups
go together, and has a classifier tell real lineups from simulated ones. Then it scores both
fields' payout lines on the week's real points and on simulated slates, and grades the
user's entries and a sample of real lineups against each (see phase 6).

`ffsim replay` tests every simulator on real contests (phase 7, `ffsim/replay.py`). For
each played week with ETR's projections kept, each simulator simulates the slate from what was
known before the week and grades lineups as the weekly run does. Each lineup's real finish
then scores the grades: real lineups where the contest's final standings are kept, and lineups
drawn from the weekly run's field. It reports each simulator's top fifth and top 2% (how often
they finished in the top 1%, and their ROI), the log score of its top-1% and cash chances
against a constant chance, and where two simulators disagree (see phase 7). `ffsim verdict`
takes phase 7's rule on the replays and the walk-forward on ETR's slates: it put Scrimmage in
the usual weekly run, and taken again at phase 9 step 7 it took the default simulator out.
Neither sees how real the games look, and from phase 9 on they don't decide what goes into the
engine.

The real and simulated play-by-play share one event format (`scrimmage/log.py`). It
has one row per snap or timeout, with the clock recorded in whole seconds as the
official play-by-play records it. Timeouts are put back where they were called:
nflverse lists most of them one row late (phase 1b, step 1), and some after the last
snap of a quarter (step 4b).

## Progress

Classifier AUC, real 2025–26 games against simulated ones (0.5 = cannot tell):

| Stage | Games | Drives | Plays |
|-------|------:|-------:|------:|
| First version, no betting lines | 0.996 | 0.73 | 0.97 |
| Replaying each game with its line | 0.90 | 0.70 | 0.95 |
| Clock, timeout and kneel-down rules | 0.80 | 0.62 | 0.95 |
| Clock recorded in whole seconds, as the official play-by-play does | 0.79 ± 0.06 | 0.61 | 0.65 |
| Timeouts where they were called, time before a timeout, quarter ends (phase 1b steps 1–3) | 0.73 ± 0.04 | 0.61 | 0.65 |
| The offence's choice after each play, run-out inputs, late pass-or-run (phase 1b step 4) | 0.72 ± 0.04 | 0.60 | 0.64 |
| Late-game plays, fourth down, the last seconds of each half (phase 1b step 4b) | 0.69 ± 0.03 | 0.60 | 0.64 |
| Field zones near the offence's own goal line (phase 1b step 5) | 0.70 ± 0.03 | 0.60 | 0.63 |
| Real plays replayed where they happened; team strength recalibrated (phase 1b step 6) | 0.66 ± 0.03 | 0.58 | 0.63 |
| Lines priced with each team's style; what the line doesn't know, drawn per game (phase 1b step 7) | 0.67 ± 0.02 | 0.59 | 0.63 |
| Each team's no-huddle use and pace (phase 2 step 1) | 0.64 ± 0.03 | 0.59 | 0.63 |
| Boosted pass-or-run model; each team's pass rates by situation, and its game plan (phase 2 step 2) | 0.64 ± 0.03 | 0.58 | 0.63 |
| Each head coach's fourth-down and two-point habits with the team (phase 2 step 3) | 0.64 ± 0.03 | 0.58 | 0.63 |
| Each team's shotgun, play-action and personnel habits (phase 2 step 4) | 0.65 ± 0.03 | 0.58 | 0.63 |
| How each team's dropbacks end: sacks, scrambles, throws at or behind the line and deep (phase 2 step 5; play and drive folds keep each game whole) | 0.65 ± 0.03 | 0.58 | 0.61 |
| Each team's strength on runs, on offence and on defence (phase 2 step 6) | 0.64 ± 0.04 | 0.57 | 0.60 |
| Strength changes how plays end only part of the time; runs at a quarter of it (phase 2 step 7) | 0.62 ± 0.04 | 0.57 | 0.60 |
| Each game's plan follows its line; each defence's pass habit (phase 2 step 8) | 0.64 ± 0.03 | 0.57 | 0.60 |
| Strength keeps series on schedule more than it lengthens gains (phase 2 step 9) | 0.64 ± 0.03 | 0.58 | 0.60 |
| How each game's dropbacks end follows its line (phase 2 step 10) | 0.65 ± 0.03 | 0.58 | 0.60 |
| Each game's no-huddle use follows its line; tempo follows home field (phase 2 step 11) | 0.63 ± 0.04 | 0.58 | 0.60 |
| Each game's tempo on the day: its no-huddle use and pace swing by draws of their own (phase 2 step 12) | 0.64 ± 0.03 | 0.57 | 0.60 |
| Close games late: the clock with a field goal in hand, timeouts by the score, late plays at each offence's own level (phase 2 step 13) | 0.61 ± 0.03 | 0.58 | 0.60 |
| Score effects through the fourth quarter: pass and no-huddle use by the score, a huddle after each break (phase 2 step 14) | 0.60 ± 0.04 | 0.57 | 0.60 |
| Late waits by the seconds left, trailers who snap again, the QualityMap's habits as teams are replayed (phase 2 step 15) | 0.61 ± 0.03 | 0.57 | 0.60 |
| Offences that need the clock stopped in a half's last minute throw deeper and get out of bounds (phase 2 step 16) | 0.61 ± 0.03 | 0.57 | 0.60 |
| Each offence's sacks on the day: its sack habit swings by a draw of its own; the late windows count whole seconds (phase 3 step 6) | 0.60 ± 0.03 | 0.57 | 0.61 |
| Kicks and turnovers hand over the right spot (phase 5 step 5; seeds 0 / 1 from here on) | 0.591 / 0.639 | 0.571 / 0.573 | 0.595 / 0.604 |
| The engine as phase 8 found it (phase 8 step 1) | 0.574 / 0.579 | 0.574 / 0.579 | 0.599 / 0.604 |
| Each game moves how each offence's dropbacks end (phase 8 step 2) | 0.608 / 0.576 | 0.575 / 0.568 | 0.603 / 0.600 |
| Plays take as long as real ones, with their spread (phase 8 step 3) | 0.588 / 0.601 | 0.570 / 0.580 | 0.579 / 0.593 |
| Each half-season played by a fit without it; the play classifier sees the play before; both logs count flags, the clock after a flag and a snap's yards alike (phase 9 step 1) | 0.586 / 0.594 | 0.565 / 0.573 | 0.569 / 0.576 |
| The kicking side tries an onside kick where real sides do (phase 9 step 2) | 0.635 / 0.594 | 0.579 / 0.579 | 0.572 / 0.577 |
| Flags at each season's rate and each game's own, on kicks and before tries; the clock after a flag played by the real rule (phase 9 step 3) | 0.610 / 0.569 | 0.578 / 0.561 | 0.574 / 0.576 |
| Late timeouts at the recent seasons' rate, a defence concedes only three scores down, each season's own pace; flags by down and distance, with a first down only where their kind gives one (phase 9 step 4) | 0.544 / 0.580 | 0.524 / 0.509 | 0.564 / 0.572 |
| Every line played at the recent seasons' real scoring; edges to ±1.95, a third play weighed beyond 1 (phase 9 step 5) | 0.548 / 0.543 | 0.517 / 0.506 | 0.564 / 0.565 |

Phases 4, 6 and 7, and phase 9 steps 6 and 7, didn't change how games play. From phase 5 on
each row gives seeds 0 and 1; the folds' sd is about 0.02 for games and 0.01 for drives and plays,
and the two seeds of one engine have differed by up to 0.05 for games. The rows before phase
9 fit on 2021–26, the seasons they replay included, and take each team's habits from the
season they replay. From phase 9 step 1 on, each half of a season is replayed by a fit on
every other game, with each team's habits from the season's other half.

Box scores against the current play-by-play simulator (`ffsim.pbp`). The same
2025–26 games were each replayed four times; 930 real team-games:

| Per team per game | Real | Old engine | New engine | After 1b steps 1–3 | After step 4 | After step 4b | After step 5 | After step 6 | After step 7 | After phase 2 step 1 | After phase 2 step 2 | After phase 2 step 3 | After phase 2 step 4 | After phase 2 step 5 | After phase 2 step 6 | After phase 2 step 7 | After phase 2 step 8 | After phase 2 step 9 | After phase 2 step 10 | After phase 2 step 11 | After phase 2 step 12 | After phase 2 step 13 | After phase 2 step 14 | After phase 2 step 15 | After phase 2 step 16 | After phase 3 step 6 |
|-------------------|-----:|-----------:|-----------:|-------------------:|-------------:|--------------:|-------------:|-------------:|-------------:|---------------------:|---------------------:|---------------------:|---------------------:|---------------------:|---------------------:|---------------------:|---------------------:|---------------------:|---------------------:|---------------------:|---------------------:|---------------------:|---------------------:|---------------------:|---------------------:|---------------------:|
| Classifier AUC (real vs real: about 0.5) | – | 0.61 | 0.63 | 0.61 | 0.61 | 0.60 | 0.58 | 0.57 | 0.55 | 0.56 | 0.51 | 0.52 | 0.53 | 0.53 | 0.54 | 0.53 | 0.52 | 0.53 | 0.52 | 0.53 | 0.53 | 0.52 | 0.52 | 0.51 | 0.51 | 0.53 |
| Points | 23.0 | 22.3 | 22.4 | 22.1 | 22.3 | 22.5 | 22.3 | 22.4 | 22.4 | 22.3 | 22.4 | 22.5 | 22.4 | 22.3 | 22.3 | 22.4 | 22.4 | 22.3 | 22.3 | 22.5 | 22.3 | 22.5 | 22.2 | 22.3 | 22.4 | 22.2 |
| Plays | 60.6 | 61.3 | 62.6 | 61.7 | 61.8 | 62.0 | 61.9 | 61.7 | 61.5 | 61.4 | 61.4 | 61.4 | 61.5 | 61.6 | 61.6 | 61.4 | 61.5 | 61.4 | 61.5 | 61.4 | 61.5 | 61.5 | 61.4 | 61.4 | 61.4 | 61.5 |
| Dropbacks | 36.4 | 37.0 | 37.9 | 37.4 | 37.4 | 37.7 | 37.5 | 36.9 | 36.7 | 36.7 | 36.6 | 36.7 | 36.8 | 36.8 | 36.9 | 36.7 | 36.8 | 36.7 | 36.8 | 36.7 | 36.8 | 36.8 | 36.7 | 36.7 | 36.7 | 36.8 |
| Completion rate | 64.4% | 64.1% | 62.9% | 63.3% | 63.2% | 63.1% | 63.3% | 64.1% | 63.9% | 63.9% | 63.8% | 63.8% | 63.5% | 63.2% | 63.2% | 64.1% | 64.0% | 63.9% | 63.9% | 64.0% | 63.9% | 64.1% | 63.9% | 64.0% | 64.0% | 63.7% |
| Yards per pass attempt | 7.12 | 7.08 | 6.86 | 6.92 | 6.88 | 6.89 | 6.90 | 7.00 | 6.95 | 6.97 | 6.95 | 6.95 | 6.94 | 6.91 | 6.89 | 6.97 | 6.96 | 6.99 | 6.98 | 6.99 | 6.98 | 6.99 | 6.95 | 7.00 | 6.98 | 6.94 |
| Interceptions | 0.72 | 0.78 | 0.88 | 0.83 | 0.85 | 0.84 | 0.84 | 0.78 | 0.78 | 0.78 | 0.78 | 0.77 | 0.79 | 0.80 | 0.79 | 0.75 | 0.75 | 0.75 | 0.76 | 0.75 | 0.74 | 0.76 | 0.76 | 0.74 | 0.77 | 0.76 |
| Sacks | 2.38 | 2.48 | 2.70 | 2.64 | 2.66 | 2.63 | 2.66 | 2.45 | 2.47 | 2.46 | 2.44 | 2.45 | 2.51 | 2.40 | 2.42 | 2.40 | 2.35 | 2.37 | 2.37 | 2.38 | 2.39 | 2.36 | 2.37 | 2.37 | 2.38 | 2.37 |
| Punts | 3.65 | 4.05 | 4.20 | 4.05 | 4.07 | 4.14 | 4.14 | 3.81 | 3.81 | 3.83 | 3.80 | 3.79 | 3.83 | 3.86 | 3.89 | 3.78 | 3.77 | 3.83 | 3.81 | 3.82 | 3.85 | 3.83 | 3.84 | 3.81 | 3.83 | 3.87 |
| Rushing yards | 116 | 118 | 117 | 117 | 117 | 117 | 117 | 118 | 119 | 118 | 118 | 118 | 117 | 117 | 118 | 118 | 117 | 117 | 117 | 117 | 117 | 118 | 118 | 117 | 117 | 117 |
| Game total points, sd | 14.0 | 13.8 | 13.6 | 14.1 | 14.1 | 14.0 | 13.6 | 13.3 | 13.6 | 13.7 | 13.9 | 13.6 | 13.9 | 13.7 | 14.0 | 14.0 | 13.9 | 13.8 | 13.6 | 13.5 | 13.7 | 13.7 | 13.6 | 13.7 | 13.7 | 13.5 |
| Winning margin, sd | 14.0 | 13.5 | 14.5 | 14.3 | 14.2 | 14.3 | 14.5 | 13.6 | 14.3 | 13.9 | 14.2 | 14.1 | 14.2 | 14.2 | 14.2 | 13.6 | 14.0 | 14.0 | 13.8 | 14.1 | 14.0 | 13.9 | 13.9 | 13.9 | 13.7 | 13.6 |

The real column changed with step 6. It has 28 more team-games (the 2026 season has
gone on; the earlier columns were measured against 902). Its points are now the final
scores. The box scores took the score shown before each snap, which misses a game's
last score when no snap follows it (56 of 930 team-games), so real points read 22.8
instead of 23.0. `ffsim.pbp.validate.real_box_scores` did this too until December
2026 and now takes the final scores as well (`final_scores`); the step 6 column was
measured against the final scores, and its AUC is 0.57 either way.

The phase 2 columns each average four runs that differ only in the QualityMap's seed.
The map's level moves by about 0.1 point between seeds; with the replays' own noise, step
1's four runs' points ranged from 22.1 to 22.6 a team (the lines implied 22.4) and their
AUCs from 0.55 to 0.57. Single runs in the earlier columns move as much. Step 2's AUCs
ranged from 0.50 to 0.53, as real box scores against each other (0.52): the classifier
can no longer tell them apart. No mean moved beyond noise; the spreads did. Each team's
pass rates by situation and its game plan (phase 2 step 2) make its pass volume move
from game to game more as real teams' does: dropbacks per team-game have an sd of 7.6
(step 1 7.1, real 8.3), and the share of a team's plays that are dropbacks 9.9 points
(9.1, real 10.2). Step 3's AUCs ranged from 0.49 to 0.55, and no mean moved beyond noise.
Step 4's ranged from 0.52 to 0.54; sacks, interceptions and completions moved a little, but
replays with the same seeds put most of that down to chance (step 4 below). Step 5's ranged
from 0.52 to 0.54 too. Sacks came back to real (2.40 a team; step 4 2.51, real 2.38), while
the completion rate and yards per attempt moved a little away from it: team strength now
picks between two plays that ended the same way, so the edge that holds teams to their lines
comes out of completions instead of sacks (step 5 below). Step 6's ranged from 0.53 to 0.55.
Its four runs put the spread of game totals at 13.9 to 14.1 (step 5's 13.5 to 13.8, real
14.0); the rest moved within noise. Step 7's ranged from 0.52 to 0.54. Completions,
interceptions and yards per attempt came back toward real (64.1%, 0.75 and 6.97; step 6
63.2%, 0.79 and 6.89; real 64.4%, 0.72 and 7.12): to score the lines the engine plays its
offences a little below neutral, and keeping the worse of two plays now changes how a play
ends only part of the time (step 7 below). The spread of winning margins read 13.4 to 13.8
(step 6 13.8 to 14.5, real 14.0); in `check` it reads 13.5 to 14.4 (real 13.9), and over
all 2021–26 games 13.8 and 14.2 (real 14.1). Step 8's ranged from 0.52 to 0.53, and no mean
moved beyond noise; the spread of winning margins read 13.7 to 14.3 (real 14.0). Step 9's
ranged from 0.51 to 0.55, and no mean moved beyond noise: the four runs' punts read 3.76 to
3.88 a team (step 8 3.74 to 3.81), and their spreads of game totals 13.4 to 14.2 (real 14.0).
Step 10's ranged from 0.50 to 0.53, and no mean moved beyond noise: the four runs' spreads of
game totals read 13.4 to 13.9, and of winning margins 13.5 to 14.1 (real 14.0 both). Step 11's
ranged from 0.51 to 0.54; fitted on eight different subsamples of each run, the classifier
averages 0.522 over the four (step 10's 0.526), and no mean moved beyond noise. Plays per
team-game spread a little more (sd 8.1; step 10 8.0, real 8.3). The four runs' points read
22.1 to 22.9 a team (step 10 22.0 to 22.6); over all 2021–26 games (`teams`, four seeds) 22.3
(step 10 22.2, real 22.6), while `check`'s game totals did not move (44.6 a game over five
seeds; step 10 44.7). Step 12's ranged from 0.51 to 0.54 (over eight subsamples of each run 0.525;
step 11's 0.522), and no mean moved beyond noise: the four runs' plays read 61.4 to 61.6 a team
(step 11 61.3 to 61.5) and their points 22.2 to 22.4 (22.1 to 22.9). Step 13's ranged from 0.51
to 0.52 (over eight subsamples of each run 0.525, as step 12's). Points rose a little: the four
runs read 22.4 to 22.6 a team (step 12 22.2 to 22.4; the lines implied 22.4), and over all
2021–26 games 22.4 (`teams`, four seeds; step 12 22.3, real 22.6). Rushing yards read 117.8 to
118.4 (116.4 to 117.6, real 116.2) and interceptions 0.76 (0.74, real 0.72); the rest moved
within noise. Step 14's ranged from 0.50 to 0.54 (over eight subsamples of each run 0.519;
step 13's 0.525). Points fell: the four runs read 22.2 to 22.35 a team, each below step 13's
with the same map seed by 0.07 to 0.43, and over all 2021–26 games 22.2 (step 13 22.4, real
22.6). With the new shifts the QualityMap rates the replayed offences a little lower (step 14
below); the rest moved within noise. Step 15's ranged from 0.48 to 0.53 (over eight subsamples
of each run 0.518; step 14's 0.519). Points came back a little: the four runs read 22.1 to
22.5 a team (22.3 on average; step 14 22.2 to 22.35, 22.2), and over all 2021–26 games 22.4
(`teams`, four seeds; step 14 22.2, the lines 22.3, real 22.6). Step 14's drop was mostly
chance: the four runs replay each game with the same draws whatever the map's seed. The
QualityMap's league now draws its habits about as teams are replayed (step 15 below); the rest
moved within noise. Step 16's ranged from 0.50 to 0.52 (over eight subsamples of each run
0.520; step 15's 0.518). Its four runs' points read 22.3 to 22.5 a team (22.4 on average; step
15 22.1 to 22.5, 22.3), and over all 2021–26 games 22.3 (`teams`, four seeds; step 15 22.4,
the lines 22.3, real 22.6): the map's own noise. Interceptions read 0.75 to 0.79 (0.77 on
average; step 15 0.74, real 0.72), about 0.01 of it from offences that need the clock stopped
late, which now throw deep as often as real ones (step 16 below); the rest moved within noise.
Phase 3 step 6's ranged from 0.51 to 0.55 (over eight subsamples of each run 0.526; step 16's
0.520). Each offence's sacks now spread from game to game as real ones do (sd 1.74 a
team-game; step 16 1.64, real 1.76). The four runs' points read 22.0 to 22.4 a team (22.2 on
average; step 16 22.3 to 22.5, 22.4), each under step 16's with the same map seed, but over
all 2021–26 games 22.3 (`teams`, four seeds; step 16 22.3, the lines 22.3, real 22.6): the
four runs replay each game with the same draws whatever the map's seed, as at step 14, and
step 6 changed every game's draws. The rest moved within noise.

The new engine's box scores are now a little closer to real than the old engine's,
and it also produces a full play-by-play the old engine cannot: the game clock and
play clock, timeouts, the two-minute warning, hurry-up, spikes, kneel-downs and
overtime rules. It still runs a play more per team than real games (gap 1 below). Its
points follow the betting lines, which in 2025–26 implied 22.4 points a team while the
teams scored 23.0. Until step 6 the offences were handicapped even further, to make up
for an engine that scored too much (average quality −0.11). That cost completions and
added sacks and interceptions. Step 6 took most of it away: the handicap was −0.04, and
through phase 2 about −0.07 (1.1 points). Phase 2 step 7 halved what a unit of quality is
worth: the handicap reads −0.10, about 0.8 points, and costs completions and interceptions
only part of the time. This box-score AUC moves by about 0.03 between runs (one step-4 run
gave 0.57). The spread of game totals moves too: in `check`, two step-4b versions that differ only
in the last seconds of a half gave 13.4 and 14.0. Over 7,200 replayed games each,
step 5 averages 13.6 and step 4b 13.8. And the real spread itself differs between
seasons: 13.6 in 2021–24, 14.0 in 2025–26. 465 real games are too few to judge it, so
step 7 replayed all 1,552 regular-season games of 2021–26 with their lines. There the
engine's spreads of totals and margins now match real games.

The engine plays 2,000 games in 5.7–6.1 seconds on one thread, with or without team
habits. Phase 2 step 2 made it about 10% slower: its boosted pass-or-run model costs more
to ask than the logistic one it replaced (step 1 took 5.1–5.5, step 7 5.2–6.1; in earlier
runs step 6's code took 5.8 and step 5's 5.3). Step 3 added nothing (5.7–5.9). Timings
move by about half a second between runs. Each replay, `check` included, first builds
the QualityMap from 40,000 simulated games: about 80 seconds (70 before step 2). Step 4
added nothing measurable either: timed one after the other on a machine slower than the
one above, step 3's code took 7.2–8.5 seconds and step 4's 7.1–8.1, and the QualityMap 96
and 100 seconds. Fitting the models now takes 34 seconds instead of 14 (the league's look
shifts are fitted on every play). Step 5 added nothing measurable: timed one after the
other, step 4's code took 6.8–7.3 seconds and step 5's 6.9–7.3, and fitting 35 and 36.
Step 6 added nothing either: timed in turn, twice each, step 5's code took 7.0–7.6 seconds
and step 6's 7.0–7.6, and fitting 35–37 and 34–35. Nor did step 7: step 6's code took
6.8–7.3 seconds and step 7's 6.9–7.6, and fitting 34–35 both. Nor did step 8, which works
out each game's plan before the game: on a quieter machine, step 7's code took 4.7–5.4
seconds and step 8's 4.7–5.5, and fitting 26–29. Nor did step 9, though the engine now checks
whether each pair of plays succeeded: step 8's code took 5.1–5.9 seconds and step 9's
5.1–5.8, and fitting 31–33 and 32. Nor did step 10, whose endings follow each game's line:
step 9's code took 5.0–5.5 seconds and step 10's 5.2–5.7, and fitting 32–33 and 29–33.
Nor did step 11, whose tempo follows each game's line and home field: on a slower machine,
timed in turn four times each, step 10's code took 7.1–8.8 seconds and step 11's 7.5–9.1
(both 7.5–8.5 in the last two rounds), and fitting 42–45 and 43–44.
Nor did step 12, which draws each game's tempo: on a faster machine, timed in turn twice
each, step 11's code took 6.4–7.1 seconds and step 12's 6.5–7.7 (on average 6.8 and 6.9),
and fitting 31–32 and 32–33. Nor did step 13, whose late rules ask a little more of a few
snaps: on a slower machine, timed in turn twice each, step 12's code took 7.5–10.6 seconds
and step 13's 8.1–10.3 (on average 8.9 and 9.2), and fitting 42–43 and 41–48. Nor did step
14, whose offences look at a few more things before each snap: on a faster machine, timed in
turn twice each, step 13's code took 6.4–7.8 seconds and step 14's 6.8–8.5 (on average 7.3
and 7.5), and fitting 39–42 and 41–43.
Nor did step 15, whose late waits are drawn nearest the seconds left: timed in turn four
times each, step 14's code took 7.2–8.8 seconds and step 15's 7.2–9.7 (on average 7.8 and
8.2, and 7.4 and 7.3 in the last round; a profile puts the new draws at under 1% of the
engine's time), and fitting 36–40 and 38–42.
Nor did step 16, whose offences that need the clock stopped late may draw a play again:
timed in turn four times each, step 15's code took 5.7–8.4 seconds and step 16's 5.8–8.1
(on average 6.8 and 6.9), and fitting 35–41 and 38–43 (the new shifts add about 3 seconds).

## What the engine does now

- **Clock.** Each play's duration from snap to whistle depends on the play type and
  yards, fitted from 2021–26's plays that ended with the clock stopped (5.5 seconds on
  average), and spreads about that average as theirs do, with a long tail (phase 8 step 3).
  Time between plays is
  drawn from real snaps in the same situation: whether the clock was running,
  stopped or restarting after the ball went out of bounds or a flag (by the kind of flag;
  phase 9 step 3); six windows of the game;
  five score groups; and whether the offence hurried to the line (no-huddle) or
  huddled. Recent seasons only, and not the waits after plays that end within 45 seconds
  before the two-minute warning or the end of the first or third quarter, which may be cut
  short there (phase 2 step 14). In the last two minutes of each half, where real waits
  shorten as the time runs down, they come from all seasons, drawn from those nearest the
  same seconds left (phase 2 step 15). Each team's own pace, and home field, then move it
  (team habits and game plans, below). The time before a spike comes from real spikes. The
  time that runs before a timeout comes from real timeouts called by the same side in
  the same window (the last 30 seconds of each half apart: there a timeout comes about
  a second after the play) and with the same score: a side behind calls at once, one
  ahead lets the play clock run first, and an offence with a field goal in hand (one a
  field goal would tie or put ahead, at the opponent's 35 or closer, in the last two
  minutes of the game or overtime) lets the clock run down before its timeout and kicks
  after it (phase 2 step 13). Near the end of the first and third quarters the offence
  snaps again only as often as real offences do with that many seconds left; otherwise
  it lets the quarter run out. In the last 30 seconds of each half, an offence that
  neither calls a timeout nor spikes snaps again as often as real offences do in the
  same situation. Field position matters most: before the half, inside the opponent's
  35 four times in five, from its own 30 or deeper hardly ever. A hurried snap or a
  spike then gets off before time runs out. An offence with a field goal in hand does not
  let a running clock run out on it: in the last 30 seconds it calls a timeout, or without
  one spikes in the last 20 on first to third down, unless the defence calls one first; it
  always snaps again before time runs out, and a kneel to set up the kick lets the play
  clock run, but not out (phase 2 step 13). Nor does an offence one score behind in the
  fourth quarter with 10 seconds or more left: it always snaps again (phase 2 step 15).
  The engine has the two-minute warning, the out-of-bounds rule inside the last two
  minutes of the first half and the last five of the second, full play-clock runoff
  after a kneel-down, and the clock after a flag as the real rule has it: outside those
  windows, a flag on a running clock restarts it once the flag's own play is over, and
  offences seldom hurry after one, as real ones don't (phase 9 step 3).
- **Decisions.** All fitted to real games: pass or run (a boosted model on the down,
  distance, field position, margin, the clock in the half and the game, both sides'
  timeouts, whether the offence went to the line without a huddle, and how urgent the
  margin is for the minutes left; phase 2 step 2; with a shift in log-odds of its own for
  each of seven fourth-quarter states the trees miss: an offence ahead in the last two
  minutes of the game and one with a field goal in hand, step 13; and by the score before
  5:00, from 5:00 to 2:01 and in the last two minutes, step 14, fitted over what each game's
  line adds; and one for an offence that needs the clock stopped in a half's last minute with
  no timeout left, which seldom runs, step 16); fourth down (punt,
  field goal or go: one boosted model on the same inputs as the clock decisions, so
  late in a game the choice turns on the score and the clock together. It is fitted on
  fourth downs without a flag before the snap, and a flag takes the place of a play the
  engine calls as often as the season's flags do at its distance (13% to 21% of fourth-down
  snaps over 2021–26, at the level of 2025–26, the fit's latest two seasons, times the
  game's level), and of a punt or a field goal as often as real flags in kick formation do
  (4.2% and 3.0%), so it asks for each that much more often; phase 2 step 3 and phase 9
  steps 3 and 4);
  field-goal accuracy; going for two. When a play ends, the defence may call a timeout, in
  the first half's last two minutes and the fourth quarter's last five at the recent
  seasons' rate (phase 9 step 4).
  Otherwise the offence makes one choice,
  fitted to real snaps: huddle, hurry to the line, spike, or call a timeout. This
  sets no-huddle use at every score, not only late, with a shift in log-odds for seven
  states of the score through the fourth quarter. After a timeout or the two-minute
  warning, and before a possession's or a quarter's first snap, the offence huddles, and
  before those first snaps it seldom calls a timeout (phase 2 step 14). The defence's
  timeout, the offence's choice, the kneel-down and the last-second field goal all know
  whether the offence could kneel out the clock whatever the defence does with its
  timeouts, and whether it just knelt. The defence's timeout and the offence's choice are
  also fitted on plays after which a half ran out, so they do not assume that another
  snap always follows.
  Kneel-downs, including the victory formation when the clock can be run out; a
  defence more than 16 points down lets it run, and one closer keeps stopping the clock
  (`engine.CONCEDE`; 8 points until phase 9 step 4). In the last five minutes of the game a side tied
  kneels as often as real ones do (to play for overtime or to set up a kick), and so does
  one down 1–3 in field-goal range (phase 2 step 13). Last-second field goals on early
  downs. The boosted models are 60 rounds of 31 leaves: as accurate on later seasons as
  120 of 15, and quicker to ask after every play.
- **Outcomes.** Play results are real plays drawn from 168 situations (play type ×
  down × distance × field zone). The field zones mirror each other: 1–5, 6–10, 11–20
  and 21–50 yards from either goal line. This covers yards, completions, sacks,
  scrambles, turnovers, touchdowns, penalties and out-of-bounds. Within a situation, a
  play is drawn from the fifth of its plays (at least 200) that started nearest the
  ball. Where at least 50 of the situation's plays had the same yards to go, it is
  drawn from those. Among them the snap first picks its look (shotgun or not, play-action
  or not, and the personnel: 20 looks), in proportion to how many of them have it, tilted
  by the league's shift in the situation and the offence's habits, and then a play of that
  look (phase 2 step 4). A dropback then picks how it ends the same way, among that look's
  plays: a throw 1–19 yards downfield, one at or behind the line, one 20 yards or more, a
  sack or a scramble; and then a play of that look and ending (phase 2 step 5). A real
  touchdown that started closer to the goal line than where the ball is now scores only
  as often as real runs or dropbacks that got that far went the extra distance;
  otherwise it stops short (step 6). In the last two
  minutes of the first half and the last five of the fourth quarter they come from
  real plays in the
  same situation at the same point in the game and score: before the half, the offence
  ahead or not; at the end of the game, ahead, down 0–16 or down 17 or more, with offences
  down one score (1–8) from 5:00 to 2:01 apart (phase 2 step 13). A late
  situation with fewer than 60 real plays draws from the same situation at other
  times. In the last minute of each half an offence that needs the clock stopped (before the
  half at any score; in the fourth quarter and overtime tied or down 1–8 without a field goal
  in hand) tilts its dropbacks' endings further, as real ones do in its state: with no timeout
  left in the last 15 seconds toward throws 20 yards or more and away from throws at or behind
  the line, sacks and scrambles. And a dropback of the look and ending drawn that would leave
  the clock running is kept only as often as real ones in its state leave it running, and
  otherwise drawn again from the same look and ending: with no timeout in the last 15 seconds
  about a third as often after a first down and a fifth as often short of one (phase 2 step
  16). Punts, kickoffs (under the current kickoff rules) and flags are drawn from their
  own real pools. Flags come at each season's own rate, times a factor each game draws
  that all of its drawn flags share: before the snap and on the play, in kick formation on
  fourth down, before a try, and standing with a try or a field goal (phase 9 step 3). A
  flag on a snap comes at its down and distance's own rate and is drawn from real flags
  there, and gives a first down only where its kind or its yards do (phase 9 step 4). A
  kickoff is a touchback where the real kick drawn was one.
- **Team strength.** A team's edge is set from the spread and total. It draws a
  second play of the same look and ending and keeps the better one (or the worse one) in
  proportion to that edge. A second play that ends differently replaces the first only part
  of the time: 0.3 of the time when one is complete and the other not, 0.2 when one is a
  turnover (0.15 until phase 2 step 10). So strength shows mostly in how far plays go, as
  real teams' does (phase 2 step 7). And one that kept the series on schedule replaces a first one that did too only
  0.4 of the time (`models.play_success`: the ball kept and 40% of the yards to go gained on
  first down, 60% on second or all of them on third and fourth, or a first down or a
  touchdown), so a strong offence succeeds more often rather than gaining more on plays that
  succeed, as real ones do (phase 2 step 9). Designed runs are played with a quarter of the
  edge, plus the offence's run edge and less the defence's run stop (phase 2 steps 6 and 7).
  Late in each half the real plays drawn already carry the edge of the offences they came
  from (being ahead late goes with the line and with the day's form), so each late
  situation's part of it is first taken off the offence's edge (`models.LATE_QUALITY`;
  phase 2 step 13). In the last minute of each half an offence that needs the clock stopped
  keeps the better of two plays only when both leave the clock alike (phase 2 step 16).
  The edge a line calls for comes from simulated games (the QualityMap): 40,000 games
  with random edges and habits, so that the map knows how much of a line a team's habits
  already deliver (a fast team runs more plays, so it needs less edge to score its
  line), and how scoring bends when both offences are far from neutral or a habit is far
  from the league's. Both teams' edges are solved for together (step 7). The map's games
  draw each habit a little wider than teams are replayed with it (1.2 times its root mean
  square over 2021–26 games), so that it is fitted where real teams play (phase 2 step 15).
  The map aims each side at its line plus the recent seasons' real scoring over their lines
  (`models.line_level`, +0.63 points a side on 2025–26): the line sets which team is the
  stronger and by how much, and real scoring the level (phase 9 step 5). Up to 1 either way
  a unit of edge is worth about 7 points a game (8.4 before phase 2 step 9). Beyond 1, a third
  play is drawn and weighed against the one kept, with the chance of what is beyond 1, up to
  ±1.95 (`engine.QUALITY_MAX`), at about 4.7 points a unit. Against an average offence the
  engine holds a team to 11.4 points at −1.95 and takes it to 34.3 at +1.95 (at ±0.95, the
  clip until phase 9 step 5, 17.6 and 28.5). A quarter of the map's offences have edges over
  the whole reach, and its curve has cubic terms in both edges.
- **Team habits.** Each team plays its own habits, measured on its real games (the
  season replayed in `check`, the other half of it in `teams`) and shrunk toward the
  league by how much those games show:
  - how much more often it passes than the league in the same situation, beyond what
    each game's line gives it (game plans, below), in each of five situations: early
    downs outside the opponent's 20, early downs inside it, third and fourth downs, the
    last two minutes of the first half, and the last five minutes of the game and
    overtime. Each
    follows the team's habit on early downs (more strongly in the red zone, on third
    and fourth down and before the half; less at the end of the game) plus a part of
    its own;
  - how often the offences its defence faces pass, beyond their own habits, outside the
    end of each half;
  - how often it goes to the line without a huddle: a shift to the offence's choice on
    first to third down outside the end of each half, with a shift of its own when down
    9 or more, beyond what each game's line and home field give it (game plans, below);
  - how many seconds it lets run before a huddled snap, and before a no-huddle one, beyond
    what home field gives it;
  - how it lines up: how often it is in the shotgun, on dropbacks and on runs; how often its
    dropbacks are play-action; and how often it uses 12, 21, 13 and other personnel
    groupings instead of 11, on dropbacks and on runs. Each is a shift to the mix of looks
    among the real plays a snap draws from. A season without the data (personnel in 2026)
    plays its head coach's habits with the team from other seasons, at the strength they
    carry over;
  - how its dropbacks end: how often it is sacked, scrambles, throws at or behind the line
    and throws 20 yards or more, each a shift to the mix of endings among the real plays of
    the look drawn, beyond what each game's line gives it (game plans, below); and on third
    and fourth down with 7 or more to go, how much more or less often than that it throws at
    or behind the line and deep;
  - its head coach's habits with the team: going for it on fourth down over the
    engine's model, outside the end of each half and, at 0.45 of that strength plus a
    part of its own, in the last two minutes of the first half, the last five of the
    game and overtime; and going for two after a touchdown. These last from season to
    season, so they are measured on all of the coach's games with the team (in `teams`,
    all but the half replayed; in `check`, the seasons the engine is fitted on).

  The tempo habits came with phase 2 step 1, the pass habits by situation with step 2,
  the coach's habits with step 3, the looks with step 4, the endings with step 5 (on third
  and fourth and long with step 10) and the defences' pass habit with step 8.
- **Game plans.** Each offence's pass habits move with the points its line expects of it:
  0.039 in log-odds for each point over 22.4 on early downs outside the opponent's 20 (about
  0.8 points of pass rate), and in each other situation that times the slope its habit
  follows there. Outside the end of each half they also move with the habit of the defence
  it faces (`teams.game_plans`; phase 2 step 8). How its dropbacks end moves with its line
  too (`teams.ENDING_LINE`; phase 2 step 10): per point over 22.4, it is sacked on 0.15
  points fewer of its dropbacks, throws at or behind the line on 0.24 fewer and deep on 0.12
  more, and on third and fourth down with 7 or more to go at or behind the line on 0.32
  fewer and deep on 0.33 more. Its tempo moves with its line and with home field
  (`teams.HURRY_LINE`, `HURRY_HOME` and `PACE_HOME`; phase 2 step 11): per point over 22.4
  it goes to the line without a huddle more often, by 0.037 in log-odds (about 0.2 points
  of its snaps) and by 0.076 when down 9 or more; at home by 0.18 more than away (about 0.9
  points); and at home it snaps 0.39 seconds sooner than away, huddled or not. The QualityMap prices each
  game's plans as it prices the habits.
- **What the line doesn't know.** Each game draws its own conditions around the line: each
  offence's edge moves by a draw with an sd of 0.19 (its form on the day, about 1.3 points),
  and both move together by one with an sd of 0.28 (conditions both teams share, about 1.9
  points each). Sized in step 7 (0.08 and 0.10 then), scaled in phase 2 step 5 to keep their
  points when a unit of edge came to be worth fewer, and sized again in phase 2 steps 7 and 9.
  Each offence also draws its game plan: outside the end of each half, its pass habit moves by
  a draw with an sd of 0.19 in log-odds, about 3.7 points of pass rate, beyond what its line
  gives it (phase 2 steps 2 and 8). And it draws its tempo (phase 2 step 12;
  `models.HURRY_GAME_SD`): outside the end of each half its no-huddle habit moves by a draw
  with an sd of 0.81 in log-odds (down 9 or more by 0.88 of it plus 0.55 of its own), centred
  where it is played so that its share over games stays the habit's, and its seconds before
  huddled snaps by one of 0.78 seconds that goes against it (correlation −0.33), plus one of
  0.40 seconds that both offences share. And each offence draws its sacks on the day (phase 3
  step 6; `models.SACK_GAME_SD`): its sack habit moves by a draw with an sd of 0.30 in
  log-odds, centred so that its sacks over games stay the habit's. It is drawn after the line
  has set the offence's edge, so a game it is sacked more in is one it scores less in, as in
  real games.
- **Players** (`scrimmage/players.py`; phase 3 steps 1 to 5). Teams play the games; players
  are credited after each play by a layer with random numbers of its own, so a game plays the
  same with it or without it. Each side of a game has its players, each with a share of the
  team's targets and of its designed carries (what they had a game in the team's other games
  that season and, in a game a regular missed, a part of what their position is short of;
  phase 3 step 5) and lifts in each situation, and one quarterback who throws and another who
  relieves them. A dropback thrown to a receiver goes to a player drawn by their targets times
  their lifts in the play's situation: its depth (eight bands of air yards), the field zone
  (inside the 5, 6 to 10, 11 to 20, farther out), the down and distance (first, second, or
  third and fourth with 1–3, 4–6 or 7 or more to go), the state of the game (normal; the last
  two minutes of a half; the fourth quarter 9 to 16 points apart; the third quarter 17 or more
  apart; the fourth 17 or more apart), the offence's personnel group, whether it is in
  shotgun, and how the play ended, which the engine has played before the layer picks: not
  caught; caught, with 0 yards or less after the catch, 1–2, 3–5, 6–9, 10–19 or 20 or more; or
  a touchdown, from 5 yards out or less or from farther. A designed run goes to one drawn the
  same way by their carries, in all but the depth, and by its gain (−1 or less, 0, 1–2, 3–4,
  5–6, 7–9, 10–14, 15–19, 20 or more) or a touchdown from 1–2, 3–5 or 6 or more yards out. The
  lifts are their role's (`roles.situational_lifts`, over 2021–26, each steadied by two
  targets or carries at a lift of 1; phase 3 step 4), and by depth their own, shrunk toward
  their role's (phase 3 step 2). Each game every player's share swings: for the whole game
  their targets and their designed carries are multiplied by draws of their own, lognormal
  with an sd by role (in the log, 0.21 to 0.67 for targets and 0.19 to 0.94 for carries;
  receivers' and tight ends' few carries don't swing), each divided by what it adds to the
  player's share on average, so shares hold over games and when one player gets more of the
  ball the others get less. A back's two draws go together (a correlation of 0.31 for the
  first running back, 0.72 for the second and 0.24 for the others), and so do the first and
  second wide receivers' targets, at 0.39 (phase 3 step 3, sized again at step 5). Scrambles
  and sacks are those of the quarterback throwing, and a fumble lost is charged to whoever had
  the ball. When the games are replayed with their players (`roles.replay_players`), each
  offence's sack and scramble habits that game move toward its quarterback's: by
  three-quarters of the gap, in the log-odds, between the quarterback's own rates outside that
  half-season and the team's in the season's other half (phase 3 step 4). Players leave games
  partway through (phase 3 step 5). The quarterback who throws leaves for good before a team
  play with a chance by the period, the margin and whether their side trails: 0.02% a play
  level or leading by 8 points or less and 0.08% trailing, rising late in wide games to 2% a
  play trailing by 25 or more in the last 7:30 and 37% leading by as much; from then on the
  relief (the other quarterback with the most dropbacks a game) throws, scrambles and takes
  their designed carries. The regular running backs, wide receivers and tight end leave with
  an injury at real regulars' rates (1.3% to 2.1% of their games, by role), after a team play
  drawn toward the middle of the game (the 38th at the median). A pick that would have gone to
  a player who has left goes, 60% of the time, to the first player below the starters at their
  position if still in (the fourth wide receiver for any of the first three, the second tight
  end; for the first running back the second 64% of the time and the third 36%), and is
  otherwise drawn again among those still in. Each player's shares are raised by what leaving
  takes from them on average, so they hold over games. A successful two-point try is a pass
  66% of the time, as 238 of 358 were in 2021–26 (to the quarterback and a receiver), and
  otherwise a run, its receiver or runner drawn as on a short third down at the goal line, its
  result unknown. Players score DraftKings points as in the old engine, two-point conversions
  included, and each defence scores from the engine's box score: sacks, takeaways, return
  touchdowns, safeties and the points it allowed, leaving out the other side's defensive
  touchdowns, which its offence gave up.
- **Slates** (`scrimmage/slates.py`; phase 4 step 1). A slate's games are played with the
  players it needs, from what was known before the week only: the games with a slate team in
  them, with their lines from the play-by-play once played, else from the schedule (step 4). The game model is fitted
  on the four seasons before. Each team's habits come from its games before the week: the
  season so far and, while that is fewer than 8 weeks, last season's last weeks to make them
  up. Each side's players are its active roster for the week (each team's latest, for a week
  whose roster isn't out yet), less those listed Out or Doubtful, who have played in the last
  two seasons, with every active quarterback and the slate's starter throwing (on a real slate,
  each team's top-projected quarterback). Each has the targets, designed carries and dropbacks a game of
  their earlier games, each game counting half as much every 4 games back (the weighting that
  best predicted the next game's targets and carries over 2023–25), with their position's
  usual as one more game before all of them; times their chance of playing, the share of their
  recent weeks on the active roster and off the injury report in which they took a snap (a
  quarterback who has not played gets nothing: he only takes over). Where a position is short
  of what the team has given it (a regular out), 60% of the shortfall goes to its players, as in
  the players measure. Lifts come from the plays before the week, and the starter's own sack
  and scramble rates move his team's habits as in the measure. A slate with projections fits
  each player's share to theirs (step 2): four rounds of 500 plays of each game move each
  back's, receiver's and tight end's targets and designed carries until their share of their
  team's points is their projection's (the starting quarterback's designed runs move too),
  each team's points left on its line. A slate's points are then its games' plays (phase 9
  step 6): nothing scales or draws them after the games. (`ffsim simulate --engine scrimmage`
  and the weekly run then scale each player's points onto their projection, outside the engine:
  `ffsim.scrimmage_engine.level_on_projections`, and the README's "Scrimmage on a slate" for
  why. The walk-forward and this plan's figures are of the games as played.) A real slate lists who plays: on a
  team it has, a back, receiver or tight end it leaves off, or projects at 0, doesn't play.
- **Overtime.** The current rules: a 10-minute period with two timeouts each in the
  regular season, 15-minute periods in the playoffs. Both teams get the ball, and a
  defensive score on the first possession wins.
- **Descriptions** (`scrimmage/describe.py`; phase 5 steps 1 to 3). Each event can be
  written as the official play-by-play's line: the clock and the formation, the play's set
  phrases, the spot where it ended and the yards, touchdowns, turnovers and safeties, kicks,
  flags and timeouts. Each simulated snap, flag, punt and kickoff logs the real event the
  engine drew it from (`source`, its row in `GameModel.sources`) and is written with that
  play's details, moved to where the simulated game had it: a pass's length and direction, a
  run's direction and gap, who tackled the ball carrier or how they went out of bounds, a
  flag's kind and formation, a kick's length, where it landed and the return. Field goals,
  tries, kneels and spikes take a real one's details, of the same kind and result. The yards,
  spots, clock, score and timeouts stay the simulated game's. Timeouts, and events whose real
  play the reader can't read, are written from their log alone. Each simulated snap's log row
  keeps its own yards (`own_yards`, to where the play ended, as the official text counts them)
  beside `yards`, which runs to the next snap.
- **Names** (`scrimmage/names.py`; phase 5 step 3). Every player is named as the official text
  names them ("17-J.Allen"). The passer, the target and the ball carrier are those the player
  layer picked, which the engine logs play by play (`passer`, `receiver`, `carrier`). Everyone
  else a drawn play names is the simulated side's player of the real one's role in the
  replayed game: position group and depth by snaps in earlier games, returners and kickoff
  kickers by their order. The table behind it holds each 2021–26 game's players with their
  official names, built from the rosters, the snap counts and the play-by-play's own text.
- **The game's own rows** (`scrimmage/describe.py`; phase 5 step 4). A game's text starts with
  "GAME", ends with "END GAME" and has "END QUARTER n" after each quarter, and its timeouts
  are numbered as the officials number them. A drawn play keeps its replay review or
  challenge where the simulated game could have had it, and its linemen reporting as
  eligible, direct or aborted snap and measurement. A player the player layer takes out (the
  engine logs who left after each play, `left`) was injured on their last play; a drawn
  play's injury takes its player out for a while, and most come back, with the official
  text's note. Each play starts where the texts before it left the ball.
- **Play-by-play files** (`scrimmage/playbyplay.py`; phase 5 step 5). A simulated game can be
  written as nflverse's play-by-play, one `play_by_play_<season>.csv.gz` a season: the
  description and every column the real games' reader takes, by nflverse's conventions, with
  the real game's line and coaches. Whatever reads real games reads them as they are (`read_pbp`,
  `load_events`, `games_table`). Read back, a game gives its own log again, but for the timeouts
  a lost challenge in its text cost (gap 9) and the clock after a play out of bounds at a late
  window's edge (gap 10).

## Known gaps, biggest first

Measured by `check`, which prints most of these, on the 2025–26 replays (each game
twice, averaged over two seeds) against the real games. Figures are per game, real
first, and after step 6 unless marked; neither step 7 nor phase 2 steps 1 to 4 moved
gaps 1 and 2 by much. Gap 3 comes from replaying every 2021–26 game (`teams`), and so does
gap 5; gap 6 from replaying them with their players (`players`); gaps 7 to 10 from the text and
play-by-play files of the 2025–26 replays (`describe`).

1. **Too many plays:** 121.2 against 123.2 (rush and pass plays in regulation: 120.4
   against 122.5), 21.0 drives against 21.5, 7.3 punts against 7.6. Steps 1–3 of
   phase 1b took away 40% of the extra plays and step 6 another 20%. The pace at
   normal tempo is right. The handicap that used to feed the extra plays is nearly
   gone (step 6), and the extra plays are there with both offences neutral too: the
   engine then runs 61.7 plays a team, as many as the 2021–26 offences whose plays it
   draws (61.6), but 2025–26 offences ran 60.6. They had fewer drives (10.4 a team
   against 10.6 over 2021–26; the engine 10.5) and fewer first downs (17.8 against
   18.2; the engine 18.5). Weighting the play pools toward 2025–26 was not needed for
   points and has not been tried for plays. Step 4b added 0.15 punts: its fourth-down
   model calls as offences did over 2021–26, and 2025–26 offences go for it more often
   in midfield (27% of fourth downs between the 45s against 24% in 2021–24). Weighting
   recent seasons in that model did not predict 2025–26 better. After phase 2 step 3
   (three seeds) the engine punts 7.54 times a game (step 2 7.66) and tries 3.94 field
   goals (3.84, real 4.09): each nearer real by about two standard errors. It goes for
   it on 3.02 fourth downs a game (3.01, real 3.07). Step 4's three seeds gave 7.75 punts
   and 3.84 field-goal tries, mostly by chance (step 4 below). After phase 2 step 7 (three
   seeds) it runs 122.1 rush and pass plays in regulation (step 6 122.4), 21.3 drives
   (21.5) and 7.6 punts (7.8): turnovers now follow the line as real ones do, and the
   handicap no longer adds them (2.39 a game; step 6 2.52, real 2.39). After phase 2 step 8
   (three seeds): 121.9 plays, 21.2 drives and 7.6 punts. After phase 2 step 9 (three
   seeds): 122.2 plays, 21.35 drives and 7.6 punts. Its handicap is now −0.14 in units of
   quality (step 8 −0.10; the same points), and when strength replaces fewer plays that
   succeeded, a handicap costs more of them their success: over 2021–26 the engine's plays
   succeed 47.3% of the time (step 8 47.5%, real 47.9%), so it has a few more drives. In the
   box scores (four map seeds) plays did not move (61.4 a team; step 8 61.5). After phase 2
   step 10 (five seeds): 122.1 plays, 21.4 drives and 7.7 punts (7.5 to 7.8), and 61.5 plays
   a team in the box scores. After phase 2 step 11 (five seeds): 121.9 plays, 21.35 drives and
   7.6 punts, and 61.4 plays a team in the box scores. After phase 2 step 12 (five seeds): 122.2 plays,
   21.45 drives and 7.7 punts, and 61.5 plays a team in the box scores. Each game's tempo adds
   about 0.2 plays a game: over all 2021–26 games (four seeds each) 122.7 in regulation against
   step 11's 122.5 (real 122.3). After phase 2 step 13 (five seeds): 122.0 plays, 21.4 drives
   and 7.6 punts, and 61.5 plays a team in the box scores. After phase 2 step 14 (five seeds):
   121.9 plays, 21.3 drives and 7.6 punts, and 61.4 plays a team in the box scores; over all
   2021–26 games 122.3 (step 13 122.6, real 122.3). After phase 2 step 15 (five seeds): 121.8
   plays, 21.4 drives and 7.7 punts, and 61.4 plays a team in the box scores; over all 2021–26
   games 122.4 (step 14 122.3, real 122.3). After phase 2 step 16 (five seeds): 122.0 plays,
   21.4 drives and 7.6 punts, and 61.4 plays a team in the box scores; over all 2021–26 games
   122.5 (step 15 122.4, real 122.3). After phase 3 step 6 (five seeds): 122.0 plays, 21.5
   drives and 7.75 punts (step 16 7.6), and 61.5 plays a team in the box scores; over all
   2021–26 games 122.5 plays and 7.8 punts, as at step 16 (real 122.3 and 7.7). After phase 8
   step 3 (eight seeds of every 2021–26 game with its players), with plays as long as real
   ones where the clock stops after them and spread as theirs, 2025–26's games run 121.7 rush
   and pass plays in regulation (step 2 122.3, real 120.5), and replays of 2021–24 fitted on
   those seasons alone 123.8 (six seeds; step 2 124.3, real 123.2). What's left, from phase 8
   step 3's split of 2025–26's clock (seed 0): more of the engine's plays stop the clock (more
   incompletions, and more plays out of bounds late in halves), less is left on the clock at
   the quarters' last snaps (66 seconds a game against 76) and penalties take less time (96
   against 103), while its kneel-downs take more (29 against 21). And the engine draws two
   seasons' pace together, so the slower of the two runs more plays than real (2025 2.1 a game
   over, 2026 0.1 under; replayed with 2021–24's fit, 2024 2.0 over, 2023 0.3 under). The
   waits after plays that leave the clock running come from one pool for runs and completions,
   where real ones differ: within the pool's quarters, score groups and tempos, the seconds
   from an in-bounds run to the next snap spread with sd 5.4 and from a completion with 6.3,
   the engine's with 6.2 both, and real offences go to the line without a huddle after 18% of
   those completions and 8% of those runs, the engine's after 15% and 10% (2025–26, seed 0).
   After phase 9 step 3 (seeds 0 and 1, out of sample): 121.3 and 121.4 rush and pass plays in
   regulation (step 2 121.6 and 121.6, real 120.5), 21.1 drives (real 21.0) and 7.4 punts (real
   7.3). Flags now take as much of the clock as real ones: 108.5 seconds of regulation a game,
   replayed in sample, against 105.3, where they took 95.0. After phase 9 step 4: 121.3 and 121.6
   rush and pass plays in regulation (real 120.5), 21.5 and 21.8 drives (real 21.0) and 7.9 and
   8.0 punts (real 7.3). Each season now waits its own seconds before a snap, which brought
   2026's plays to real (120.7 and 121.4 against 121.2; step 3 120.0 and 120.8). But 2025 still
   runs 1.8 over in both seeds, and the cause is its drives, not its pace. The engine's flags had
   given 2.6 false first downs a game (a flag's first down was read off the next snap's down),
   which kept its series alive: 71.2% of its series from 1st and 10 ended in a first down or a
   touchdown, against 69.7% real. With flags as real ones, 68.7% do, on third down and fourth
   down most: so each drive is shorter and more fit in a game. Replayed with every line's total
   1.27 points higher, at real scoring, 21.6 and 21.4 drives. Real 2025 offences kept series alive
   more often than 2026's (70.0% against 69.3%), with 0.8 fewer drives a game and as many first
   downs, where the engine draws both seasons' plays from one pool (21.6 drives against 20.6 in
   2025, 21.7 against 21.4 in 2026).
2. **The end of each half.** Steps 4 and 4b fixed how offences choose between
   huddling, hurrying, spiking and a timeout, how often they pass, what they do on
   fourth down, how late plays turn out, and when they let a half run out. What is
   left:
   - **Games don't tighten late.** Real games are within 8 points 47% of the time
     with 5:00 left and 51% with 2:00 left (2021–24: 49% and 50%); simulated games
     49% and 48%. From 5:00 to 2:00 real games tighten by 2 to 5 points; simulated
     ones loosen by 1. Simulated leaders still run 3.5 plays a game between 5:00 and
     2:00 (real 3.0). After 5:00 they add 2.5 points (real 2.2), trailers 3.2 (real
     3.3–3.6). These last two were measured after step 4b.
   - **Fourth-quarter timeouts.** Defences take each chance to stop the clock at the
     real rate, but the leaders' extra plays give them more chances: 1.25 timeouts
     between 5:00 and 2:00 (real 1.00), leaving 0.73 for the last two minutes (real
     1.03). Offences call 0.46 there (real 0.57). The last snap of a game comes with
     18.6 seconds left (real 23.1).
   - **The last seconds of the first half.** Take first-half drives that start with
     0:45–2:00 left at the offence's own 40 or worse. Real offences score on 36% and
     let the half run out on 13%; simulated ones score on 27% and run out on 19%. In
     the last two minutes of the half offences call 1.45 timeouts (real 1.39) and
     defences 1.17 (real 1.44). The last snap comes with 7.3 seconds left (real 8.3).
   - **Spikes:** 0.30 a game against 0.32.
   - **Timeouts while the clock is stopped** in the last two minutes of each half
     (after an incompletion, icing the kicker, two in a row): 0.71 a game against 0.94,
     and 0.10 against 0.12 right before a field goal (after step 4b).
   - **After phase 2 step 11** (five seeds), with each game's no-huddle use and pace
     following its line and home field, none of these moved beyond noise: games within 8
     points 49% of the time with 5:00 left and 47% with 2:00 left (step 10 49% and 48%),
     defences' timeouts 1.26 between 5:00 and 2:00 and 0.71 in the last two minutes (1.25
     and 0.73), the last snap of a game with 18.6 seconds left (18.1) and of the first half
     with 7.7 (7.5), and first-half drives from the offence's own 40 or worse scoring on 27%
     and running out on 20% (28% and 20%).
   - **After phase 2 step 12** (five seeds), with each game's tempo drawn, none moved beyond
     noise: games within 8 points 49% of the time with 5:00 left and 49% with 2:00 left (step
     11 49% and 47%), defences' timeouts 1.26 between 5:00 and 2:00 and 0.75 in the last two
     minutes (1.26 and 0.71), the last snap of a game with 18.5 seconds left (18.6) and of the
     first half with 7.6 (7.7). First-half drives from the offence's own 40 or worse scored on
     29% and ran out on 17% (27% and 20%), but over all 2021–26 games (four seeds each) on 27%
     and 19% both before and after (real 33% and 14%).
   - **After phase 2 step 13** (five seeds), with offences that have a field goal in hand
     stopping the clock, timeouts by the score and late plays at each offence's own level,
     games go to overtime more often (the check's 2025–26 games 5.3%, step 12 4.9%, real
     5.8%; over all 2021–26 games 5.2%, 4.5% and 6.2%), but they still don't tighten: within
     8 points 49% of the time with 5:00 left and 49% with 2:00 left (step 12 49% and 49%; over
     all 2021–26 games 48% and 48%, real 48% and 51%). The rest moved within noise: defences'
     timeouts 1.22 between 5:00 and 2:00 and 0.77 in the last two minutes (1.26 and 0.75),
     offences' 0.52 in the last two minutes (0.51), the last snap of a game with 18.1 seconds
     left (18.5) and of the first half with 7.5 (7.6), and spikes 0.27 a game (0.28).
     First-half drives from the offence's own 40 or worse scored on 28% and ran out on 19%
     (29% and 17%; its seeds read 18% to 22%), over all 2021–26 games on 28% and 18% (27% and
     19%; real 33% and 14%).
   - **After phase 2 step 14** (five seeds), with pass and no-huddle use by the score through
     the fourth quarter and a huddle after each break, games still don't tighten: within 8
     points 51% of the time with 5:00 left and 50% with 2:00 left (step 13 49% and 49%; over
     all 2021–26 games 49% and 48%, real 48% and 51%). Offences call a few more timeouts
     before the late windows (1.29 a game; step 13 1.23, real 1.19). The rest moved within
     noise: defences' timeouts 1.21 between 5:00 and 2:00 and 0.81 in the last two minutes
     (1.22 and 0.77), offences' 0.54 in the last two minutes (0.52), the last snap of a game
     with 18.0 seconds left (18.1) and of the first half with 7.6 (7.5), and spikes 0.27 a
     game (0.27). First-half drives from the offence's own 40 or worse scored on 27.5% and ran
     out on 18.5% (28.5% and 19%), over all 2021–26 games on 26.5% and 19% (28% and 18%; real
     33% and 14%).
   - **After phase 2 step 15** (five seeds), with late waits drawn by the seconds left and
     trailers one score down that snap again, games still don't tighten: within 8 points 50%
     of the time with 5:00 left and 49% with 2:00 left (step 14 51% and 50%; over all 2021–26
     games 49% and 49%, real 48% and 51%). First-half drives from the offence's own 40 or
     worse score a little more often and run out less: on 28.5% and 17% (27.5% and 18.5%),
     over all 2021–26 games on 28% and 17% (26.5% and 19%; real 33% and 14%). Spikes 0.29 a
     game (0.27; over all 2021–26 games 0.29, real 0.27). The rest moved within noise:
     defences' timeouts 1.20 between 5:00 and 2:00 and 0.79 in the last two minutes (1.21 and
     0.81), offences' 0.53 in the last two minutes (0.54), and the last snap of a game with
     17.9 seconds left (18.0) and of the first half with 7.5 (7.6).
   - **After phase 2 step 16** (five seeds), with offences that need the clock stopped in a
     half's last minute playing for it, games go to overtime about as often (the check's
     2025–26 games 5.6%, step 15 5.8%, real 5.8%; over all 2021–26 games 5.3%, 5.1% and 6.2%)
     and still don't tighten: within 8 points 51% of the time with 5:00 left and 50% with 2:00
     left (step 15 50% and 49%; over all 2021–26 games 50% and 48%, real 48% and 51%).
     First-half drives from the offence's own 40 or worse run out less: they score on 28.5%
     and run out on 14.5% (28.5% and 17%), over all 2021–26 games on 30% and 15% (28% and 17%;
     real 33% and 14%). The first half's last snap comes a little later, with 7.2 seconds left
     (7.5, real 8.3; over all 2021–26 games 7.1, 7.7 and 9.5), and spikes are fewer, 0.27 a
     game (0.29, real 0.32; over all 2021–26 games 0.255, 0.29 and 0.27), as fewer plays leave
     the clock running. Offences call 0.57 timeouts in the last two minutes of the game (0.53,
     real 0.57). The rest moved within noise: defences' timeouts 1.19 between 5:00 and 2:00
     and 0.77 in the last two minutes (1.20 and 0.79), and the last snap of a game with 17.7
     seconds left (17.9).
   - **Trailing offences' last drives** (left when phase 2 closed; over all 2021–26 games,
     four seeds). They still run out more often than real ones (down 4–8, 28% against 20%;
     down 1–3, 25% against 20%), and games go to overtime less often (5.3% against 6.2%), with
     fewer tying scores in the last 30 seconds (2.45 per 100 games against 3.4). Down 1–3, the
     engine tries a field goal on 29% of its last drives (real 40%), and 15% of those that run
     out end in field-goal range (real 2%), 7% with 3 seconds or more left at their last snap
     (real none). With 10 to 20 seconds left and the clock running, offences without a timeout
     spike 64% of the time (real 84%), snapping a play instead after one short of a first
     down. Leaders up 4–8 at 5:00 score more than real ones from then on (2.45 points against
     2.24). Taking it up would start from how real offences one score down end their last
     drives: when they spike, when they settle for the kick, and with how many seconds left.
   - **After phase 3 step 6** (five seeds), with each offence's sacks drawn on the day and the
     late windows counted in whole seconds, the end of each half moved within noise: games go
     to overtime 6.2% of the time in the check's 2025–26 games (step 16 5.6%, real 5.8%) and
     5.6% over all 2021–26 games (5.3%, real 6.2%), the first half's last snap comes with 7.3
     seconds left (7.2, real 8.3) and the game's with 17.6 (17.7), and spikes are 0.27 a game
     (0.27, real 0.32).
   - **The last seconds, as the text shows them** (phase 5 step 1, two seeds, 2025–26).
     Simulated field goals come with 0 or 1 second on the clock 3.7% and 4.6% of the time
     (real 1.2%), and with 2 to 4 seconds 3.5% and 3.1% (real 8.2%). Simulated timeouts come
     at 0:00 0.34% and 0.46% of the time (real never) and at 0:01 2.35% and 2.44% (real
     0.64%), and snaps of any kind at 0:00 0.09% and 0.11% (real 0.002%). Simulated offences
     stop the clock for the last kick later than real ones. Some of it may be rounding: the
     log cuts the engine's clock down to the whole second, and the official play-by-play
     almost never shows 0:00 before a snap or a timeout.
   - **Late in close games and in two-score games** (phase 8 step 3, over all 2021–26 games,
     seed 0 at step 2). Real games bound for overtime run 17.1 plays from 5:00 of the fourth
     quarter (the engine 14.9) on 3.61 possessions (3.19), with 1.66 scores after 5:00 (1.41),
     0.92 of them touchdowns (0.64). In games within 1 to 8 points at 5:00 the side behind
     scores 3.54 points from then on (3.32), 10.2% go to overtime (7.7%), and in the last two
     minutes the side ahead at 5:00 runs 2.77 plays (2.37), 62% of them dropbacks (55%).
     Defences call 1.12 to 1.18 timeouts a game between 5:00 and 2:01 (real 0.93 to 0.95) and
     0.61 in the last two minutes (real 0.68 in 2021–24, 0.84 in 2025–26). Down 9 or more in
     the last two minutes, a real defence calls one on 20 to 21% of its chances and the
     engine's on 4 to 5%, since its kneel rule has a defence two scores down concede. Taking
     that rule to 16 points played the last two minutes of games 9 to 16 apart at 5:00 as real
     ones go (the leader's plays 1.14 against 1.17 real and 0.89 before, its kneel-downs 1.43
     against 1.37 and 1.59, the timeouts 1.03 against 1.07 and 0.76) but added plays (0.26 a
     game over 2021–26, four seeds), so it waits on gap 1. Real 2025–26 defences tied or up 1
     to 8 call more timeouts in the last two minutes than 2021–24's (62.5% and 29.9% of their
     chances against 48.6% and 21.8%).
   - **After phase 9 step 4** (seeds 0 and 1, out of sample), with the concede rule at 16 points
     and the defence's late timeouts shifted to the recent seasons' rate: down 9 to 16 in the
     fourth quarter's last two minutes a defence calls one on 78% and 76% of its chances with
     the clock running (real 66% in 2025–26 and 48% in 2021–24; step 3 9%), down 17 or more on
     4% and 5% (real 1% and 6%). Defences call 0.67 and 0.71 timeouts a game there (real 0.83;
     step 3 0.65; on 4,000 games of each step's in-sample fit 0.78 against 0.64), and there are
     4.24 and 4.38 timeouts a game in the halves' last two minutes (real 4.44; step 3 4.08 and
     4.08). From 5:00 to 2:01 they still call 1.15 and 1.17 (real 0.92). Defences tied or up 1
     to 8 still call fewer than 2025–26's in the last two minutes (43% and 18–19% of their
     chances against 53% and 26%). The rule went in with gap 1 still open: the
     plays it adds are ones real games have in their last two minutes, and the extra plays come
     from how seldom the engine's series are kept alive (gap 1).
3. **How the two teams in a game share the ball.** Step 7 closed what was gap 3, the
   spread of scores. Replaying every 2021–26 game with its line shows what is left, as
   correlations between the two teams in a game, real against the engine after phase 2
   step 12 (four seeds): plays −0.47 ± 0.02 against −0.51 to −0.54 (after step 11 −0.53 to
   −0.55, after step 10 −0.56 and −0.53), and first downs −0.15 ± 0.03 against −0.21 to −0.23
   (step 11 −0.19 to −0.23, step 10 −0.27 and −0.23). Step 12 found where the plays' part
   comes from. With S the two teams' plays together (the game's total) and D the one's less
   the other's, they correlate as (Var S − Var D) / (Var S + Var D). Each team's plays spread
   as in real games (sd 8.3 and 8.4, real 8.2 and 8.5), and so does D (14.8, real 14.4 ±
   0.3), but S spreads too little (7.8; step 11 7.6, real 8.5 ± 0.2). Outside the late windows
   of each half it now spreads as in real games (each game's tempo, step 12); the rest is in
   the late windows and overtime (step 12 below). After step 13 (four seeds) the plays read
   −0.51 to −0.52 and first downs −0.19 to −0.22: with more games going to overtime S spreads
   a little more (7.86), overtime's part of it as in real games, but the late windows still go
   with overtime less than in real games (step 13 below). After step 14 (four seeds) the plays
   read −0.53 to −0.55 and first downs −0.17 to −0.23: S spreads a little less (7.70), with a
   few fewer games going to overtime (step 14 below). After step 15 (four seeds) the plays read
   −0.51 to −0.55 and first downs −0.18 to −0.23, with S as at step 14 (7.68). After step 16
   (four seeds) the plays read −0.53 to −0.54 and first downs −0.18 to −0.22: S spreads a
   little more (7.78), the late windows' part with it (step 16 below). In the engine a team
   ran fewer plays the higher its opponent's line, which real
   teams barely do (−0.11 a point after phase 2 step 7, real −0.01). With each game's plan
   following its line (phase 2 step 8) it was −0.04, and a team with a high line ran more
   plays (+0.26 a point; real +0.35, step 7 +0.19), yet the two teams' plays still moved
   apart more than in real games. Phase 2 step 9 made strong offences' drives take as many
   more plays as real ones' (+0.052 a point; real +0.054, step 8 +0.038), and a team with a
   high line runs +0.29 more plays a point. But they hold the ball longer than real ones
   (+1.51 seconds a drive a point; real +1.36 ± 0.20), since real strong offences also play
   a little faster (−0.04 seconds a play a point; the engine +0.00): their opponents now
   run 0.11 fewer plays a point again (step 8 0.04, real 0.01). After step 10 they held it
   1.62 seconds a drive longer a point, and their opponents ran 0.13 fewer plays a point.
   Within each team's season, a real offence snaps 0.055 seconds sooner a point of its line
   after a play that leaves the clock running (± 0.018), where step 10's snapped 0.047 later,
   as its leaders let the clock run. Step 11 made each game's no-huddle use follow its line,
   and its tempo home field: the engine's offences now snap 0.020 sooner a point there, and
   their drives take 1.39 seconds longer a point (four seeds), as real ones' do. But their
   opponents still run 0.10 fewer plays a point (within each team's season 0.12; real 0.01
   and 0.02); after step 12, 0.09 (0.10). Phase 2 closed the rest.
   The two teams' yards per play moved together more than in real games, +0.13 to +0.15
   against +0.06 ± 0.03, until phase 2 step 7 (after step 11 +0.04 to +0.07). No-huddle use
   was −0.03 against −0.35: in real games it is mostly a team's habit, while in the engine
   the score decided it and so pushed the two teams apart. Step 1 gave each team its own
   no-huddle use and paces, and it was −0.12 until step 11, whose no-huddle use follows
   each game's line and home field: −0.07 to −0.10 (four seeds); after step 12, whose no-huddle
   use also swings from game to game, −0.05 to −0.08, after step 13 −0.02 to −0.07, after step
   14 −0.05 to −0.06, after step 15 −0.04 to −0.07 and after step 16 −0.03 to −0.08. The share
   of plays that are dropbacks was −0.31 against −0.43.
   Step 2 gave each team its pass rates by situation and a game plan that moves from game to
   game, and it was −0.34 to −0.37 until step 8, whose plans follow each game's line: −0.32
   and −0.31 (two seeds), as in real games; after step 10 −0.34 and −0.33, after step 11
   −0.31 to −0.34, after steps 12 and 13 −0.30 to −0.33. After step 14, whose offences pass
   by the score through the fourth quarter as real ones do, −0.355 to −0.366: in each part of
   the game the two teams' shares correlate about as in real games, but over the whole game
   more (step 14 below); after step 15 −0.34 to −0.37, after step 16 −0.33 to −0.36.
   Phase 8 step 3 split S's variance beyond the lines by when the plays come (seed 0): normal
   times spread about as in real games (29.8 against 31.0), and most of what's missing is the
   late windows with overtime (twice their covariance 2.6 against 6.5) and the late windows
   themselves (20.2 against 22.6), close games' back-and-forth (gap 2). After it (eight seeds)
   the plays read −0.52 (real −0.47 ± 0.02) and first downs −0.21 (real −0.15 ± 0.03), with S
   at sd 8.09 (real 8.59 ± 0.19).
4. **Penalties** (mostly closed by phase 9 step 3). Real flags have become more frequent:
   11.6 a game in 2021–23, 13.1 in 2024, 12.9 in 2025 and 13.9 in 2026, counting offsetting
   and declined ones as both logs have since phase 9 step 1. The engine drew them at the rate of
   2021–26 as a whole (12.2 a game against 13.35 in 2025–26), had no pool for flags that wipe
   out a punt or a field goal (0.43 a game, nflverse's "other" plays) or for flags on tries,
   and nothing tied the two teams' flags in a game together (+0.18 in real games, −0.01 and
   +0.05 in the engine), as officiating crews and the game itself do. Step 3 draws flags at
   each season's rate, with a factor of each game's own, and plays those kinds: 13.22 and
   13.54 a game (seeds 0 and 1), 13.10 in 2025 and 13.39 and 14.12 in 2026, and the two
   teams' flags correlate +0.19 and +0.13. Step 4 draws a snap's flag at its down and distance's
   own rate, from real flags there, and gives a first down only where the flag's kind or its
   yards do: flags a game by down 3.34, 2.73, 2.48 and 0.58 (seed 0) against 3.29, 2.76, 2.45 and
   0.60, and 2.66 first downs by a flag against 2.60 (step 3 4.07, 3.02, 1.83 and 0.22, and
   5.19). What's left:
   - flags on plays that count (1.8 a game) come with the drawn plays, untouched by the
     season's rate and the game's factor;
   - real games with more flags have more snaps (a correlation of 0.165), the engine's don't
     (0.002);
   - the waits after a flag that restarted the clock run about 0.8 seconds long;
   - flags in field goal formation come only on fourth down;
   - a defence's flag on a good extra point that the offence takes as a new try (0.02 a game)
     is played as a flag that stands.

   Written with their real ones' formation (phase 5 step 2), 61.7% of the simulated flags that
   wipe out a play read "(Shotgun)" against 57.0% of 2025–26's, and 1.95% "(No Huddle)" against
   1.49% (`describe`, seed 0, after step 3; an earlier count, on other rows, had 71% against
   68%, as 2021–26's flags did: 70%, and 74% and 73% in 2023 and 2024). Those in kick
   formation read as often as real ones since step 3.
5. **Lines beyond the engine's reach.** An edge is the chance of keeping the better (or
   the worse) of two plays, so edges are clipped at ±0.95, and since phase 2 step 9 a unit
   of edge is worth about 6.7 points. On average the engine cannot hold a team much below
   16 points or take it much above 31. Replaying every 2021–26 game (four replays), teams
   whose lines implied 16 points or fewer (169 team-games, 5%) scored 1.0 points over them
   (± 0.3; after phase 2 step 9 +1.6, real −0.2 ± 0.7), and the 21 that implied more than
   31 scored 0.7 over (± 1.0; step 9 2.1 under, real −0.5 ± 2.2). In between, each
   three-point band of lines is within 0.5 points of what it implied (all of them together
   0.1 under; the level moves by 0.1 to 0.2 between map seeds). Since phase 2 step 10 how a
   team's dropbacks end follows its line, which carries about a tenth of each point of a
   line without edge (0.6 points at 28, −0.6 at 18), so the edges reach about a point
   further each way: from 16 to 31 points, against 17 to 30.5 with the same map without
   it. After phase 2 step 15 (four seeds of two replays each) those at 16 points or fewer
   scored 1.2 over (± 0.2; step 14 +0.9) and those above 31 0.6 over (± 0.9), and in between
   each band of two or three points of line is within 0.35 of it (all of them together 0.14
   over; step 14 within 0.41, and 0.06 under). The map's league now draws its habits about as
   teams are replayed with them, which took a bend out of its curve: on 2025–26 lines of 18 to
   22 points had scored 0.33 under and of 26 to 28 0.36 over (step 15 below). Without the bend
   the reach shows the more at the bottom: on 2025–26 the teams at 18 or fewer score 0.5 over
   their lines (0.4 before), and underdogs by 7 or more 0.5 over (0.15). After phase 2 step 16
   (four seeds) those at 16 points or fewer scored 1.0 over (± 0.2; step 15 +1.2) and those
   above 31 0.4 under (± 0.6; step 15 +0.6), and in between each band of two or three points
   of line is within 0.37 of it but 28 to 31 (0.66 over, ± 0.26; step 15 +0.35), all of them
   together 0.03 under (step 15 0.14 over): the map's level, as above. After phase 3 step 6
   (four seeds) those at 16 points or fewer scored 1.5 over (± 0.2; step 16 +1.0) and those
   above 31 0.4 over (± 0.6; step 16 0.4 under), and in between each band of two or three
   points of line is within 0.20 of it, all of them together 0.02 over (step 16 0.03 under);
   the defences facing the weakest offences score less than real ones for it (phase 3 step 6).
   A strength that shows in more of how plays turn out would make a unit worth more; failing
   that, the engine could draw a third play for edges beyond the clip. On past weeks played as
   slates (phase 4 step 1), where the moneyline gives the favourite more than 75%, the engine
   gives the underdog 3 to 4 points of chance more (0.240 against 0.200 at home, 0.211 against
   0.183 away), its underdogs scoring 0.2 to 0.4 points over their implied totals; real
   underdogs in those 207 games won as often as the engine's. In phase 8 step 1's tables (four
   seeds) those at 16 points or fewer scored 1.7 over (± 0.3), and since step 2 1.1 over (±
   0.3). Phase 8 step 4 moved the bottom of the reach to phase 9 step 5.

   Since phase 9 step 5 an edge goes to ±1.95: beyond 1, a third play is weighed against the
   one kept. The map plays every line at the recent seasons' real scoring (+0.63 a side on
   2025–26), and its curve reaches every line from 12 to 34 points within 0.7. Replaying every
   2021–26 game at the lines' own level (two seeds of the map), those at 16 or fewer scored 0.07
   and 0.47 over (real 0.16 under ± 0.65), those at 28 to 31 0.59 and 0.10 over (real 0.04 under
   ± 0.71) and those above 31 0.35 and 0.33 under (real 0.49 under ± 2.11). What's left:
   - The level is one number for every line and season. Around 2021–26's (+0.30), one band of
     real sides in nine lies beyond two standard errors (lines of 26 to 28 scored 1.49 over ±
     0.57), and the level moves from season to season (2021–22 −0.21, 2023–24 +0.51, 2025–26
     +0.63). A fit plays its two latest seasons' level, so `players` and `teams`, which replay
     2021–26 on one fit, play 2021–24 above their real level. Since phase 9 step 6 the level
     shows in slates' points: 2023's, at 2021–22's level, average 6.5% under real points, and
     16.7% of their stacks land above their 90th percentile (2025's, at their own level, 0.8%
     over and 9.6%).
   - Teams at 16 points or fewer score 10 or fewer in 31.8% of their games (`players`, four
     seeds) against real ones' 41.3% ± 3.9: about their lines on average, but with less of a
     tail below.
6. **A team's passing.** Replaying every 2021–26 game with its players, real teams' targets
   spread more from game to game than the engine's: sd 7.9 a game against 7.0, at about the
   same mean. Real teams' yards a pass also swing more from game to game beyond what chance
   gives (in 2025, 0.96 yards against 0.84; phase 3 step 1). A good day for a team's passing
   lifts all its receivers, so real first and second wide receivers' points go together
   (+0.08) where the engine's barely do (+0.02), though around the team's targets their shares
   go together as real ones do (phase 3 step 3). And the engine's teams pass for less: 225.5
   yards a game against 234.6, on 21.0 completions against 21.4 and with fewer long gains
   after the catch. The layer hands each role about its real share of the yards, so every
   receiver is short of real ones' yards, the first three wide receivers by 1.6 to 2.6 a game
   (phase 3 step 4). Since phase 3 step 5 the quarterback who throws no longer throws every
   pass, so the shortfall shows in their yards and points too: 219.0 passing yards a game
   against real ones' 224.3 (at step 4, throwing every pass, 225.5). It matters to stacks of a
   quarterback with two receivers, and it shows in how players go with the other side (phase 3
   step 6): a quarterback's, first running back's and wide receivers' points go with the other
   offence's dropbacks more in real games (the quarterback's +0.159 against +0.111), a first
   wide receiver's go with their own defence's sacks (+0.054 against +0.005) and against the
   other defence's takeaways (−0.047 against −0.008), a real offence's dropbacks spread more
   (sd 8.5 against 7.7), and real interceptions go with fewer points (−0.25 against −0.20).
   Phase 3 left it for a step of its own, phase 8 step 2. On past weeks played as slates
   and centred on projections (phase 4 step 3), a quarterback's real points spread more than
   his simulated ones at both ends (sd 0.961 of the real miss; 11.7% of them below his 10th
   percentile and 12.6% above his 90th), go more with his second wide receiver's (+0.327
   against +0.273) and more against his own defence's (−0.100 against −0.048), and a first
   wide receiver's go more against the other defence's (−0.166 against −0.114). Phase 8 step
   2 draws each offence's passing day: how its dropbacks end, and its quality on dropbacks and
   on runs with its game plan. Over four seeds of replays the quarterback's points spread more
   (sd 8.19 against 8.05; real 8.52 ± 0.11). What's left:
   - Real teams' passing spreads more within a season: dropbacks sd 8.02 against 7.61,
     completions 5.41 against 4.97, passing yards 68.2 against 65.3.
   - A real team that throws more than its situation says completes more that day (+0.142
     against +0.034) and runs worse (−0.122 against −0.021). Larger draws for it raise the
     points a team scores over a season, which the QualityMap takes back off its quality, and
     interceptions rise beyond real ones'.
   - A third of the quarterback's missing spread is his own running. Of the 7.7 points² by
     which his variance falls short at step 1, passing yards and the 300-yard bonus are 4.2,
     rushing 2.4 and touchdown passes 1.1. His rushing yards spread 17.1 a game against 20.7,
     and his attempts 8.07 against 9.41.
   - Where the yards go: the engine's possessions start 1.5 yards nearer the goal line (69.4
     against 70.9; 2.2 to 2.6 in replays of 2021–23, whose kickoffs come from 2025–26's plays),
     so replays of older seasons reach their lines' points on fewer yards. And yards a pass are
     0.19 to 0.30 short in every season from 2022 on, with less of a swing in yards after the
     catch (0.50 beyond chance against 0.61). Since phase 9 step 5 plays every line at real
     scoring's level they are 0.06 short over 2021–26 (7.05 against 7.11 ± 0.05), but swing
     more beyond chance within a team's season than real ones do (0.68 against 0.44 ± 0.12;
     0.56 before).
7. **Kicks the engine doesn't play** (phase 5 step 2). A punt the kicking side
   recovers after a muff: 0.77% of 2025–26's punts, about once in 18 games. The punt pool
   keeps only punts after which the other side had the ball or scored, so the engine always
   hands the ball over, and its punts are muffed 1.4% and 1.1% of the time (two seeds; real
   1.8%). A blocked field goal that is returned or recovered: the engine plays every miss as
   the other side's ball at the spot of the kick or the 20, so it writes only blocks after
   which nothing happened, and 1.0% and 1.2% of its field goals read "BLOCKED" (real 1.8%,
   nearly half of them with a recovery). Neither moves scoring by much; both show in the
   text. Nor does the engine draw a flag on a kick (gap 4): it draws flags only before a
   scrimmage snap, so "(Punt formation) PENALTY" (0.21 a game in 2025–26), "(Field Goal
   formation)" (0.05) and "(Kick formation)" (0.04) never read in its text, and "formation)
   PENALTY" is among the words that point to real whole drives (phase 5 step 4).
8. **Players' own habits in the drawn plays** (phase 5 step 3). A simulated play is a real
   one, drawn by situation from the whole league, told with the simulated side's players. Each
   player takes the role of the real play's one, so what was that player's own goes with the
   play, and a role's players share its plays alike. With names left in, the text classifier
   tells the writer's text of real events from simulated ones at 0.52 to 0.57 by kind of event,
   against 0.50 to 0.55 with names taken out (two seeds):
   - A back's own gaps and directions: runs 0.55 against 0.51. "24-B.Corum up the middle" and
     "33-J.Williams left tackle" read real, "4-J.Cook right end" simulated.
   - A kicker's lengths ("42-E.Evans kicks 65" real), a team's punts read with its long
     snapper ("Center-48-M.Fraboni, out of bounds" real), and players flagged more than their
     role's average.
   - Defenders: the star pass rushers and tacklers make more than their role's average
     ("(1-M.Parsons)", "(95-M.Garrett)" read real), and a two-way player plays only their
     listed side. By role the lines match: 64.5 tackles a team-game real against 65.0 and 64.5.
   - Linemen reporting as eligible are a team's habit (phase 5 step 4). In 2025 HOU's
     linemen reported 10.2 times a game, PIT's 9.3, ARI's 7.2 and MIA's 6.9, and the top five
     teams made 42.6% of the reports. A drawn play's report goes with its situation, not the
     simulated team, and "57-B.Fisher reported in" reads real: with the reports taken out of
     both sides' texts, runs' B drops 0.016 (seed 0).
   - The text's own drift: the official text names a defender on more incompletions each
     season (28.6% in 2021, 33.3% in 2026), so the drawn plays credit 3.7 passes defended a
     team-game against 2025–26's 4.0. Its notes drift too (phase 5 step 4): linemen reported
     as eligible 2.3 to 3.2 times a game in 2021–24, 5.8 in 2025 and 3.9 in 2026 (simulated
     3.4 and 3.5 against 2025–26's 5.0); direct snaps 0.28 in 2024 and 0.55 to 0.63 since
     (0.47 and 0.41 against 0.59); "(Virtual Measurement)" is written from 2025 on (0.02
     against 0.08), and a ruling "assisted by replay" only in 2026. Aborted snaps go the other
     way: 0.36 a game over 2021–26, 0.32 in 2025–26, simulated 0.37 and 0.40.

   Drawing each play from real plays of the players on the field, or moving a play's
   direction, length and tackler toward the simulated player's own, would carry them. It
   changes how games read, not how they play.
9. **The officials' rows the engine doesn't play** (phase 5 step 4). A drawn play brings its
   replay review or challenge, and the text keeps it where the simulated game could have had
   it; the engine itself plays none of them.
   - A lost challenge costs the engine no timeout, so the text keeps a challenge only where
     the team has a timeout to spare for those it calls later in the half: challenges 0.39
     and 0.37 a game against 0.57, and timeouts a lost challenge cost 0.17 and 0.16 against
     0.27.
   - A review goes with where the play ended, and a drawn play keeps its replay notes only
     where it went as drawn: a touchdown reversed at the 1 doesn't fit a play that now ends
     elsewhere. Replay reviews 0.51 and 0.48 a game against 0.69; rulings reversed 0.55 and
     0.53 against 0.83.
   - A fourth timeout in a half ("Timeout #4", 0.03 a game) and a runoff (0.08) aren't
     played.
   - A player's return to the game is written only for players the simulated game injured:
     1.80 and 1.78 a game against 2.36. 18% to 23% of the official text's returns since 2024
     follow no injury note.
   - Read back from the play-by-play files (phase 5 step 5), a lost challenge's timeout counts
     as real ones do, so the files give a team one timeout fewer from then on than the
     engine's log: 2.1% of events' timeouts in the 2025–26 replays.

   Playing challenges and reviews in the engine (a challenge's timeout, a review's chance by
   how the play ended) would carry them. Together the missing rows come to about one a game.
10. **The engine's own conventions** (phase 5 step 5). Written as play-by-play files and read
    back as real games are, simulated games show where the engine's log keeps a convention of
    its own:
    - **The clock after a flag** (closed by phase 9 step 3). The engine's flag ran the clock to
      the next snap, so the engine played that snap on a stopped clock: its choices there, a
      timeout to stop a running clock or a spike, saw a stopped clock. Real games' rule
      (`log.clock_after`) has the clock restart where it ran into the flag and it isn't late
      in a half: 2.8% of the replays' events. Phase 9 step 1 logged the snap as that rule reads
      it, in the whole seconds the log keeps, and step 3 plays it so: the clock restarts once
      the flag's own play is over, the offence's wait is drawn from real ones after the same
      kind of flag, and its choices see the restarted clock. Late in the first or third
      quarter it may now let that clock run out, as real offences do (`test_quarter_ends`
      no longer leaves out the snaps after a flag). At a late window's edge (0.07% of events)
      the engine counts a play as late by where it ended, and the reader by where it started;
      for a flag, the engine now reads it as the log does.
    - **A snap's yards.** `yards` runs on to the next snap, a flag after the play included.
      Real logs have the play's own (`own_yards`, which the engine logs beside it). Since
      phase 9 step 1 `check`'s measures read a simulated snap's own yards
      (`benchmark.play_yards`), as `together` does.
    - **Spikes are logged as huddled.** The engine logs a spike with `no_huddle` 0, where
      every real one is no-huddle (150 of 150 in 2024–25). The text takes a real spike's
      "(No Huddle)", so a simulated file's spike is no-huddle in its description and not in
      its `no_huddle` column.
    - **Field goals are priced a yard short.** The engine prices a kick from the spot + 17
      yards, where the make model is fitted on nflverse's `kick_distance`, mostly the spot +
      18 (88% of 2024–25's). At real 2024–25 attempts' spots that makes 85.9%, against 84.9%
      at + 18 (real 84.8%). The text reads each field goal a yard shorter than the official
      text would.

    The play classifier on the engine's log, as `check` ran it before phase 9, counted the
    first two: 0.595 and 0.604 on the log against 0.582 and 0.591 on the files read back (two
    seeds; the clock after a flag about 0.012 of it). Since phase 9 step 1 `check` reads both
    as the files do, and since step 3 the engine plays the snap after a flag as the real rule
    has it. Pricing
    field goals at the spot + 18 changes how games play: about 0.1 points a game.
11. **Onside kicks at any time** (found on 21 December, when the work so far was read
    back against the goal). Every kickoff is drawn from one pool of the newest seasons'
    kicks, whatever the score or the clock (`engine.py`, `do_kickoffs`). In a simulated 2025
    season (544 games, phase 5 step 5's files), 66 of the 95 onside kicks came in the first
    three quarters and 72 from a side ahead or tied. All 52 of real 2025's came in the
    fourth quarter from the side behind, 41 of them in the last five minutes. So a game
    late and close has no onside kick of its own to draw on (gap 2). Since phase 9 step 1
    `check`'s known-gaps report counts them: on 2025–26, 0.19 onside kicks a game real and
    0.19 and 0.16 simulated (seeds 0 and 1), 76% and 74% of the simulated ones in the first
    three quarters and 77% and 79% from a side ahead or tied, against none of the real ones.
    Kicking off in the last five minutes from behind, real teams kicked onside 49% of the
    time, the engine 2% and 0.3%. Phase 9 step 2 closed it: the kicking side tries one where
    real sides do, and none comes before the fourth quarter or from a side ahead or tied.
    Kicking off in the last five minutes from behind, the engine kicks onside 54% and 51% of
    the time: it comes to more of those kickoffs, and more where real sides nearly always
    kick onside (gap 2).
12. **A relief quarterback throws the starter's plays** (phase 3 step 5). When a player
    leaves, the game plays on as it would have: real teams' other passers gain 6.4 yards a
    pass against their usual quarterback's 7.1.
13. **Slates rescaled after the games** (phase 4 steps 2 to 4). On a slate with
    projections, each player's points are scaled to their projection after the games are
    played (`slates.centre_points`), and each team's quarterbacks, backs, receivers and
    tight ends then move up or down together by a draw of their own (`slates.team_draw`).
    So a slate's points are not its games':
    - On 20 December's slate ETR's projections for skill players totalled 7.3% more than
      the engine's own averages. The median player was scaled by 1.06 and 46% by more than
      10%.
    - Tampa Bay's skill players were scaled by 1.37 while Tampa Bay's simulated points
      stayed on its line (24.5). A quarterback's passing and their receivers' catches are
      scaled apart (Tampa Bay's quarterback by 1.22, its receivers by 1.32 to 1.39).
    - The slate measures can't see the plays for it: players' CRPS on the walk-forward has
      read 3.328 at every step since phase 4 step 2, and the default simulator, which plays
      no plays, scores as Scrimmage does on ETR's weeks (2.868 against 2.867, phase 7 step
      4). Phase 4 step 4 found that keeping each team's total as the engine plays it scores
      as well on ETR's weeks (power 0: CRPS 2.862 against 2.861).

    Phase 9 step 6 closed it. A slate's points are now its games' plays: each player's shares
    are fitted to ETR's projections, and each team's total is the engine's. A real slate lists
    who plays, and every size of team draw scored worse than none. On the walk-forward players'
    CRPS went from 3.328 to 3.283 and stacks' from 10.18 to 9.93. On ETR's weeks players' went
    from 2.867 to 2.862, and the 99th percentile's quantile score from 0.235 to 0.225. What's
    left:
    - A team's quarterback and defence are the games'. On 20 December the median quarterback
      averaged 0.96 of their projection, and the median defence 0.91.
    - On ETR's weeks real games gave 0.16% of the ball to players ETR doesn't list. The
      engine now gives it to the players ETR does list.
    - Each season's slates play their fit's level (gap 5).

## Plan

### Phase 1b: close the known gaps (done)

Do these in order. Measure each step three ways:

- `check`'s classifier AUCs, at the end of phase 1b 0.67 for games, 0.59 for drives
  and 0.63 for plays.
  With each game replayed twice, the games AUC moves by about 0.02 between seeds:
  measure with two.
- The box-score table above.
- The known gaps, which `check` reports.

Keep a step only if it doesn't make the others worse.

1. **Put timeouts where they were called** (`realdata.py`). Done. A timeout whose
   clock equals the event listed before it, while the clock moves before the event
   after it, is moved to just before that earlier event. This moves 69% of 2021–26
   timeouts. Afterwards the clock moves between a timeout and the next event 0.8% of
   the time, as it should: the clock can't run from a timeout to the snap. Lost
   coach's challenges now also count against a team's timeouts (0.24 a game). Step 4b
   extended the rule to timeouts listed after the last snap of a quarter.
2. **Time before a timeout, by window.** Done. It is drawn from real timeouts by the
   same side in the same tempo window, judged when the play ended. It is no longer
   capped by the usual wait between plays. Seconds run before a timeout, real against
   simulated:
   - first three quarters: offences 36.7 against 35.5 (before: 18.4), defences 25.7
     against 23.5 (9.7)
   - late in a half: offences 13.1 against 11.6 (9.6), defences 2.9 against 3.0 (5.2)
3. **Quarter ends.** Done. The chance that the offence snaps again before the end of
   the first or third quarter is fitted from the seconds left when the play ended, in
   5-second bins forced to rise with the seconds left: about 1% with under 15 seconds,
   11% with 25, 36% with 35, 91% with 45. When the offence snaps again, it does so
   before time runs out. Otherwise it lets the quarter run out. With 30–40 seconds
   left, simulated offences now snap again 38% of the time (real 28%, before 60%).

Steps 1–3 together, from `check` with two seeds: real, then the engine before and
after.

| Per game | Real | Before | After |
|----------|-----:|-------:|------:|
| Classifier AUC: games | – | 0.79 | 0.73 |
| Classifier AUC: drives | – | 0.61 | 0.61 |
| Classifier AUC: plays | – | 0.65 | 0.65 |
| Rush and pass plays in regulation | 120.5 | 124.9 | 123.1 |
| Drives | 21.0 | 22.5 | 22.1 |
| Timeouts in regulation | 7.3 | 6.4 | 7.1 |
| … in the last two minutes of the first half | 2.8 | 2.1 | 2.5 |
| Seconds left at quarter ends | 80 | 59 | 65 |
| Spikes | 0.32 | 0.17 | 0.22 |
| Games within 8 points with 2:00 left | 51% | 43% | 48% |

Step 1 alone took the games AUC to 0.77 (one seed). Two measures got worse:

- Defences call their fourth-quarter timeouts too early: 1.3 between 5:00 and 2:00
  (real 1.0, before 0.9) and 0.85 in the last two minutes (real 1.05, before 1.03).
  Most of this came with step 1 (1.2 between 5:00 and 2:00 with step 1 alone). That
  step also took the late-listed timeouts out of the tempo pools. Leading offences
  now let 35 seconds run between plays from 5:00 to 2:00, as real ones do; the old
  pools gave about 25.
- First-half drives from deep (gap 2) let the half run out 29% of the time: 24%
  before, 14% real. The engine's two seeds before the steps differ by 6 points on
  this measure, so the change may be noise.

All three steps are kept: the classifier and most measures improved, and both of
these are step 4's work. In the third quarter, real games leave 27 seconds on the
clock at its end, the engine 20. But the real median is 21 seconds in both the first
and third quarters, and the real third-quarter mean swings from 21 to 31 by season.
The gap comes from a few long stoppages, not a rule to fit.

4. **Clock management late in a half.** Done. When a play ends, the defence may call
   a timeout, as before. Otherwise the offence makes one choice: huddle, hurry to the
   line (no-huddle), spike, or call a timeout. One model makes it, fitted to 205,000
   real snaps from 2021–26 (gradient-boosted trees with four classes). It is asked after every play,
   so it also sets no-huddle use at normal tempo. The time before the snap is then
   drawn for that choice: from real snaps after a huddle or after a hurry (the tempo
   pools are now split by the two), from real spikes, or from step 2's timeout pool.
   The defence's timeout, the offence's choice, the kneel-down and the last-second
   field goal get two new inputs: whether the offence could kneel out the clock
   whatever the defence does with its timeouts (the victory-formation arithmetic), and
   whether the last snap was a kneel-down. A defence two scores down lets a kneel-down run, as the victory-formation
   rule already assumed (more than 16 points down since phase 9 step 4).

   Two more changes came out of the measurements:
   - Pass or run has its own terms for the last two minutes of each half and for a
     leading offence late in the game. Simulated leaders passed on 30–46% of plays in
     the last two minutes (real 13–19%, now 14–21%) and on 19–22% between 5:00 and
     2:00 (real 27–33%, now 26–30%). Before the half, simulated offences in midfield
     passed on 73–76% of plays (real 82–86%, now 80–82%). Fitted on 2025–26 and
     scored on 2021–24, the new terms also predict better.
   - The boosted decision models are smaller: 60 rounds of 31 leaves. The four-class
     choice model had made the engine twice as slow: 9.1 seconds for 2,000 games,
     against 4.8 before. It now takes 5.9.

   Results from `check` with two seeds: real, then before and after the step.

   | Per game | Real | Before | After |
   |----------|-----:|-------:|------:|
   | Classifier AUC: games | – | 0.73 | 0.72 |
   | Classifier AUC: drives | – | 0.61 | 0.60 |
   | Classifier AUC: plays | – | 0.65 | 0.64 |
   | Timeouts in regulation | 7.3 | 7.1 | 7.0 |
   | … in the last two minutes of the first half | 2.8 | 2.5 | 2.6 |
   | … by defences, fourth quarter 5:00–2:00 | 0.98 | 1.34 | 1.25 |
   | … in the last two minutes of the game | 1.63 | 1.38 | 1.10 |
   | Defence timeouts right after a kneel-down | 2.4% | 10% | 2.1% |
   | Kneel-downs | 1.57 | 1.90 | 1.81 |
   | Spikes | 0.32 | 0.22 | 0.27 |
   | Seconds left at the end of the fourth quarter | 23 | 16 | 19 |
   | Late first-half drives from deep: half ran out | 14% | 29% | 21% |
   | No-huddle when ahead / down 9+ (not late) | 4.9% / 14.0% | 10% / 10% | 6.1% / 14.2% |
   | Games within 8 points with 5:00 left | 47% | 50% | 46% |
   | … with 2:00 left | 51% | 48% | 44% |
   | Snaps in the last two minutes of the game | 7.7 | 7.7 | 6.9 |

   The step is kept: most targets moved toward real and the classifier AUCs fell a
   little. Three measures got worse, all in the last two minutes of the game:
   - Timeouts: 1.10, against 1.38 before (real 1.63). The whole drop is timeouts
     right after a kneel-down, by either side: 0.32 a game before, 0.04 now, real
     0.05. Without them the count is 1.06 both before and after. It is low because
     defences spend their timeouts between 5:00 and 2:00 (gap 2).
   - Games within 8 points with 2:00 left: 44% against 48% (real 51%). Games were less
     close at 5:00 too (46% against 50%; real 47%). From 5:00 to 2:00 the share of
     close games falls by 2 percentage points in the engine and rises by 5 in real
     games. That is step 4b.
   - Snaps: 6.9 against 7.7 (real 7.7). Leaders now run there as real ones do, and
     there are fewer timeouts and fewer close games.

   **4b. Late-game plays and the last seconds of a half.** Done. Five changes:
   - **Late plays.** In the last two minutes of the first half and the last five of
     the fourth quarter, play results come from real plays in the same situation and
     score (see "What the engine does now"). 34,000 of 190,000 real plays are late;
     128 of the 600 late situations have 60 or more plays of their own.
   - **Fourth down.** One boosted model (punt, field goal or go) on the clock
     decisions' inputs replaces the two logistic models. Fitted on 2021–24 and scored
     on 2025–26, its log loss is 0.229 against 0.304 (0.263 against 0.526 in the last
     five minutes). Choices in the last five minutes, field goal / go / punt in %:

     | Offence's margin | Real 2021–26 | Step 4 | Step 4b |
     |------------------|-------------:|-------:|--------:|
     | Down 1–3 | 49 / 38 / 13 | 10 / 60 / 30 | 34 / 44 / 21 |
     | Down 4–8 | 4 / 82 / 14 | 11 / 62 / 27 | 7 / 77 / 16 |
     | Down 9–16 | 17 / 81 / 2 | 6 / 72 / 22 | 16 / 79 / 5 |
     | Up 17+ | 18 / 25 / 57 | 37 / 6 / 57 | 23 / 24 / 53 |

   - **Pass or run** in the last five minutes has terms for the margin in scores: two
     scores down, three or more, a small lead, tied.
   - **The last 30 seconds of each half.** Whether an offence that neither calls a
     timeout nor spikes snaps again is now a boosted model on the situation, not a
     curve by the seconds left: field position decides more than the clock. Fitted on
     2021–24 and scored on 2025–26, its log loss is 0.34 against the curve's 0.62 (a
     constant scores 0.63). A hurried snap or a spike gets off before time runs out;
     real offences spike with as little as a second left. A timeout there comes about
     a second after the play.
   - **Real data.** 578 timeouts in the 2021–26 regular seasons (0.38 a game) were
     listed after the last snap of a quarter, with that snap's clock. As step 1 found
     for the others, they were called before that snap: half of them before a
     last-second field goal. They are now put there. That exposed a flaw: the
     defence's timeout and the offence's choice were fitted only on plays that another
     snap followed, so near the end of a half they learned that timeouts are the norm.
     Seven seconds before the half, after a kneel-down at its own 26, the offence
     called a timeout 84% of the time. Both models are now also fitted on the 1,957
     plays after which a half ran out (no timeout, and a huddle). That chance is now
     0.4%.

   Results from `check`'s replays with two seeds: real, then before and after the
   step.

   | Per game | Real | Before | After |
   |----------|-----:|-------:|------:|
   | Classifier AUC: games | – | 0.72 | 0.69 |
   | Classifier AUC: drives | – | 0.60 | 0.60 |
   | Classifier AUC: plays | – | 0.64 | 0.64 |
   | Games within 8 points with 5:00 left | 47% | 46% | 50% |
   | … with 2:00 left | 51% | 44% | 48% |
   | Plays by leading offences, 5:00–2:00 | 3.0 | 3.7 | 3.5 |
   | Defence timeouts, 5:00–2:00 | 0.98 | 1.25 | 1.25 |
   | … in the last two minutes of the game | 1.05 | 0.64 | 0.74 |
   | Late first-half drives from deep: scored | 35% | 22% | 26% |
   | … half ran out | 14% | 21% | 20% |
   | Kneel-downs | 1.57 | 1.81 | 1.67 |
   | Snaps in the last two minutes of the game | 7.7 | 6.9 | 7.4 |
   | Spikes | 0.32 | 0.27 | 0.27 |
   | Seconds left at the last snap of Q2 / Q4 | 8.4 / 22.7 | 7.8 / 19.1 | 7.4 / 18.5 |
   | Game total points, sd | 14.0 | 14.1 | 14.0 |
   | Correlation of the two teams' points | 0.01 | −0.01 | 0.02 |
   | Punts | 7.3 | 8.1 | 8.3 |

   The step is kept: the games AUC fell a little and most measures moved toward real,
   though none reached it. Games still loosen between 5:00 and 2:00, and defences
   still spend their timeouts early, because simulated leaders keep the ball longer
   (gap 2). Four measures got a little worse:
   - Punts: 0.15 more a game (gap 1).
   - Games within 8 points with 5:00 left: 50%, against 46% before (real 47%; 49% in
     2021–24). The share with 2:00 left rose as much, so games still loosen by 2
     points between the two.
   - The last snap of each half comes earlier: 0.4 seconds before the half and 0.6
     before the end of the game. Another version of the step gave 8.1 seconds before
     the half, so some of this may be noise.
   - First-half timeouts in the last two minutes moved apart: offences 1.52 (real
     1.38, before 1.38), defences 1.12 (real 1.46, before 1.22).

   On the way, one version of the step seemed to narrow the spread of game totals
   (13.3, with a points correlation of −0.06). Replaying 3,600 games with each change
   switched off in turn showed that this was mostly noise. Only the fourth-down model
   moved the spread, by 0.3. Real seasons differ by as much: 13.6 and −0.04 in
   2021–24, 14.0 and +0.01 in 2025–26.

5. **Backed-up offences.** Done. Near its own goal line a real offence passes less,
   is sacked less and loses fewer yards on a sack. Around midfield 7% of dropbacks end
   in a sack, at its own 11–20 6%, at its own 6–10 4.5% and inside its own 5 3%. The
   engine drew every play in the offence's own half from one pool, so near its own
   goal line it was sacked as often as around midfield and for as many yards, and many
   of those sacks became safeties: the own 6–10 gave as many extra safeties as the own
   1–5. Two changes:
   - The play pools' field zones now mirror each other: 1–5, 6–10, 11–20 and 21–50
     yards from either goal line. Of five layouts tried, a zone for the own 1–5 alone
     brought safeties from 0.14 a game to 0.10, adding the own 6–10 to 0.06, and
     adding the own 11–20 (or 11–15) to 0.05.
   - Pass or run has terms for the own 1–5 and, on top, the own 1–2: real offences
     throw on 50% of plays at their own 3–5 and 40% at their own 1–2 (56% at the own
     6–10). Without the terms the engine threw on 52% of plays inside its own 5.

   Results from `check` with two seeds: real, then before and after the step.

   | Measure | Real 2025–26 | Real 2021–24 | Before | After |
   |---------|-------------:|-------------:|-------:|------:|
   | Safeties a game | 0.042 | 0.049 | 0.140 | 0.050 |
   | Own 1–5: sacks per snap | 0.8% | 1.7% | 3.4% | 1.1% |
   | … sacks per dropback | 1.8% | 3.5% | 6.7% | 2.5% |
   | … safeties per snap | 1.4% | 2.5% | 5.4% | 2.3% |
   | … pass share | 44% | 48% | 51% | 43% |
   | … passes completed | 68% | 59% | 63% | 58% |
   | … snaps a game | 1.1 | 1.1 | 1.3 | 1.3 |
   | Own 6–10: sacks per dropback | 7.6% | 3.3% | 8.4% | 4.5% |
   | … safeties per snap | 0.8% | 0.2% | 2.2% | 0.6% |
   | Classifier AUC: games / drives / plays | – | – | 0.691 / 0.597 / 0.637 | 0.695 / 0.597 / 0.635 |

   Both targets are met: sacks on 1.1% of snaps inside the own 5, and 0.05 safeties
   a game. That is the 2021–24 rate; 2025–26 had 0.04, and each run has about 90
   safeties, so ±0.005. The step is kept. Nothing else moved beyond noise:
   - The handicap eased a little, to −0.10 from −0.11 in the box-score runs, as the
     extra safeties no longer add points.
   - Passing came out a little better in `check` (6.96 yards per attempt against
     6.80), but runs of both layouts with one seed match (6.87 and 6.88).
   - The spread of game totals came out at 13.4 in `check`, but over all of the
     step's runs it averages 13.6, against 13.8 for step 4b's code (see step 7).

   Two small differences remain inside the own 5. The engine snaps there a little
   too often, as before the step. And it completes 58% of passes there: the
   2021–24 rate, which dominates the pool, while 2025–26 has 68% on only 208 passes.
6. **Recalibrate team strength.** Done. Re-running the QualityMap alone would not
   have moved the handicap. With both offences neutral the engine scored 24.1 points
   a team, more than the 2021–26 offences whose plays it draws (22.6) and more than
   2025–26 offences (23.0). To score what the lines imply, the offences had to be
   handicapped. The planned fallback, weighting the play pools toward recent seasons,
   would have pushed the wrong way: 2025–26 offences scored more, not less.

   The extra points came from how real plays are replayed. A play is drawn from one
   of 168 situations, whose field zones are up to 30 yards wide, and is replayed from
   where the ball is now. Three things went wrong, and the engine now does this:
   - **A touchdown replayed from farther out still scored**, as if the play had gone
     as far as it needed to. At the opponent's 41–50, 2.2% of snaps scored, against
     1.1% in real games. The engine now keeps how far real runs and dropbacks go: for
     each distance, the share of plays that gain at least that much. A touchdown shows
     only that the play went at least to the goal line, so it counts that far and no
     further (a Kaplan–Meier curve). How often a play that got some distance goes 10
     yards further hardly depends on where it started: a third of the passes that
     gain 10 yards gain 20, in every zone. A touchdown replayed from farther out now
     scores only as often as real plays go the extra distance. Otherwise the play
     stops where such plays stopped.
   - **Field position within a zone.** Plays are now drawn from the fifth of the
     situation's plays (at least 200) that started nearest the ball.
   - **Yards to go within a distance group.** The groups are 1–2, 3–6, 7–10 and 11 or
     more yards, so a third-and-6 drew third-and-3s, which convert more often. Drawing
     for every real snap of 2021–26 from the plays nearest its yard line in its
     situation gave 0.44 more first downs a team a game than the real snaps gained.
     Where at least 50 of the situation's plays had the same yards to go, the play is
     now drawn from those: 0.10 extra first downs are left. A minimum of 100 plays
     leaves 0.12, and 200 leaves 0.17.

   The QualityMap's starting point, the points a team scores with both offences
   neutral, was one team's points over 4,000 games, which is uncertain by 0.15 points.
   It is now both teams' average (about 0.1).

   Not the cause: yards rounded to whole numbers (in real data a gain equal to the
   yards to go is always a first down, one yard short almost never), and the rule for
   a first down after a penalty (0.008 a team a game).

   With both offences neutral, 3,000 games, per team per game:

   | Per team per game | Real 2021–26 | Real 2025–26 | Before | After |
   |-------------------|-------------:|-------------:|-------:|------:|
   | Points | 22.6 | 23.0 | 24.1 | 23.2 |
   | Offensive touchdowns | 2.39 | 2.44 | 2.64 | 2.48 |
   | … of 0–5 yards | 1.00 | 1.02 | 0.89 | 1.00 |
   | … of 6–20 yards | 0.84 | 0.84 | 1.01 | 0.90 |
   | … of 21–40 yards | 0.33 | 0.37 | 0.41 | 0.35 |
   | … of 41 or more | 0.22 | 0.21 | 0.33 | 0.23 |
   | Field goals | 1.69 | 1.75 | 1.65 | 1.72 |
   | First downs | 18.2 | 17.8 | 18.8 | 18.5 |
   | Plays | 61.6 | 60.6 | 61.9 | 61.7 |

   The QualityMap before and after. The 2025–26 lines imply 22.4 points a team.

   | | Before | After |
   |-|-------:|------:|
   | Points a team with both offences neutral | 24.25 | 22.99 |
   | Points per unit of the team's own quality / the opponent's | 20.41 / −4.34 | 19.73 / −4.33 |
   | Average quality in the 2025–26 replays | −0.112 | −0.036 |

   `check` with two seeds, per game: real, then step 5's code and step 6's on the same
   data.

   | Per game | Real | Before | After |
   |----------|-----:|-------:|------:|
   | Classifier AUC: games | – | 0.71 | 0.66 |
   | Classifier AUC: drives | – | 0.59 | 0.58 |
   | Classifier AUC: plays | – | 0.64 | 0.63 |
   | Rush and pass plays in regulation | 120.4 | 123.3 | 122.5 |
   | Drives | 21.0 | 22.3 | 21.5 |
   | Punts | 7.3 | 8.4 | 7.6 |
   | Completion rate, first three quarters of close games | 65.2% | 63.0% | 64.6% |
   | Yards per pass attempt | 7.17 | 6.81 | 7.02 |
   | Sacks per dropback | 6.2% | 6.9% | 6.5% |
   | Turnovers | 2.39 | 2.63 | 2.44 |
   | Fourth-down tries | 3.07 | 2.82 | 2.98 |
   | Spikes | 0.32 | 0.26 | 0.30 |
   | Late first-half drives from deep: scored | 36% | 26% | 27% |
   | Kneel-downs | 1.60 | 1.63 | 1.69 |
   | Games within 8 points with 5:00 left | 47% | 50% | 49% |
   | … with 2:00 left | 51% | 50% | 48% |
   | Game total points, sd | 14.0 | 13.7 | 13.6 |
   | Winning margin, sd | 13.9 | 14.0 | 14.1 |
   | Correlation of the two teams' points | +0.01 | −0.02 | −0.04 |

   The box scores, on the same data: real, then step 5's code and step 6's.

   | Per team per game | Real | Before | After |
   |-------------------|-----:|-------:|------:|
   | Classifier AUC | – | 0.61 | 0.57 |
   | Points | 23.0 | 22.0 | 22.4 |
   | Plays | 60.6 | 61.8 | 61.7 |
   | Completion rate | 64.4% | 62.7% | 64.1% |
   | Yards per pass attempt | 7.12 | 6.79 | 7.00 |
   | Interceptions | 0.72 | 0.85 | 0.78 |
   | Sacks | 2.38 | 2.70 | 2.45 |
   | Punts | 3.65 | 4.15 | 3.81 |
   | Rushing yards | 116.2 | 116.4 | 117.8 |
   | Game total points, sd | 14.0 | 13.4 | 13.3 |
   | Winning margin, sd | 14.0 | 14.1 | 13.6 |

   Step 5's code gives different box scores today than in its column of the table at
   the top (completion rate 62.7% against 63.3%, AUC 0.61 against 0.58): the fit has
   14 more games and the replays other random draws.

   The step is kept. The handicap fell from −0.11 to −0.04, the classifier AUCs fell
   (games from 0.71 to 0.66, box scores from 0.61 to 0.57), and completions, sacks,
   interceptions, punts and drives moved most of the way to real. Touchdowns by length
   now match real games, except for 0.06 a team too many from 6–20 yards. The rest of
   the handicap is the lines: they imply 22.4 points a team, the 2025–26 teams scored
   23.0, and the engine with both offences neutral scores 23.0–23.2. Plays hardly
   moved: 61.7 a team against 60.6 (gap 1). Some measures got a little worse:
   - Rushing yards: 117.8 a team against 116.4 (real 116.2). With less handicap runs
     gain more, while passing is still a little short (7.00 yards per attempt against
     7.12).
   - Games within 8 points with 2:00 left: 48% against 50% (real 51%), though step 6's
     two seeds give 49% and 46%. With 5:00 left the share moved toward real (49%; real
     47%).
   - Kneel-downs: 1.69 against 1.63 (real 1.60).
   - The two teams' points correlate −0.04 against −0.02 (real +0.01), and the total
     points sd stays low (step 7).

   Drawing near the ball costs a few lookups per play: 2,000 games take 5.8 seconds
   against 5.3 for step 5's code on the same machine.
7. **Game conditions.** Done. The plan was a per-game factor that moves both offences
   together, sized so that the two teams' points are uncorrelated, as in real games.
   After step 6 `check` met the trigger: a total points sd of 13.6 against 14.0, a
   winning margin sd of 14.1 against 13.9, and the two teams' points correlating −0.04
   against +0.01. The trigger turned out to be noise. Measuring it properly found two
   faults in how lines set team strength, and something the lines don't know.
   - **The trigger.** 465 real games are too few to judge the spread of scores. Every
     2021–26 regular-season game (1,552) was replayed twice with its line, with two
     seeds. Step 6's engine then gave a total points sd of 13.6 (real 13.7 ± 0.3), a
     margin sd of 14.0 (real 14.1 ± 0.3), and a correlation of the two teams' points of
     −0.03 (real −0.03 ± 0.03).
   - **Some teams' style was counted twice.** Game totals rose 1.15 points for each
     point of the total line (real 0.95 ± 0.08), and games with a total over 51.5
     scored 2.7 points more than the line (real 0.5). The QualityMap was fitted with
     league-average teams. But a line already prices in how a team plays, and the
     replays add each team's pass lean and pace on top. So pass-happy, fast teams got
     their points twice: from the edge the line called for, and again from their
     style. Without leans and paces the slope was 1.02. The map is now fitted on 40,000
     simulated games with random edges, leans and paces. It takes away what both
     teams' styles give a side before it solves for the edges. A team that passes
     about 5 percentage points more often than average (a lean of 0.2) scores 0.5
     points more, and its opponent 0.3 more. A second a play slower costs each side
     about 0.2 points.
   - **The bend.** Two good offences score more together than their separate edges add
     up to. With both at +0.5, step 6's engine scored 65.4 points where the old map
     expected 61.4. The map now has terms for the product of the two edges and their
     squares, and solves each game's two edges together (by Newton's method).
   - **What the line doesn't know.** Around the points its line implies, a real team's
     points vary with an sd of 9.06 ± 0.12, and the two teams' deviations covary
     (+3.6, a correlation of +0.04 ± 0.03). With the new map the engine gave 8.71 and
     +1.7. So each game now draws each offence's edge around its line, with an sd of
     0.08 (form on the day), and a shift both offences share, with an sd of 0.10
     (conditions). Each is worth about 1.6 points a team. The map is fitted with these
     draws in place, so it allows for what they add on average.

   Every 2021–26 regular-season game replayed twice with its line, two seeds:

   | | Real | Step 6 | New map | New map and per-game draws |
   |-|-----:|-------:|--------:|---------------------------:|
   | Game total points, sd | 13.74 ± 0.27 | 13.59 | 13.22 | 13.91 |
   | Winning margin, sd | 14.12 ± 0.25 | 13.96 | 13.77 | 13.99 |
   | Correlation of the two teams' points | −0.027 ± 0.029 | −0.027 | −0.040 | −0.005 |
   | A team's points around its line, sd | 9.06 ± 0.12 | 8.85 | 8.71 | 9.17 |
   | … how the two teams' deviations covary | 3.56 | 1.68 | 1.70 | 3.30 |
   | Game totals on the total line (slope) | 0.95 ± 0.08 | 1.15 | 1.01 | 0.99 |
   | Points over the total line, totals over 51.5 | +0.45 | +2.67 | −0.24 | +0.33 |
   | … totals under 39.5 | +0.50 | −0.62 | −0.11 | +0.60 |

   An own-form sd of 0.10 with a shared one of 0.06 matched each team's spread too
   (9.08), but then the two teams' deviations did not covary (−0.1), and margins came
   out too wide (14.34).

   How the two teams in a game move together, as correlations, in the same replays:

   | | Real 2021–26 | Step 6 | Step 7 |
   |-|-------------:|-------:|-------:|
   | Points | −0.03 ± 0.03 | −0.03 | −0.01 |
   | … around their lines | +0.04 ± 0.03 | +0.02 | +0.04 |
   | Total yards | −0.03 ± 0.03 | −0.08 | −0.07 |
   | Completion rate | +0.05 ± 0.03 | −0.01 | +0.05 |
   | First downs | −0.15 ± 0.03 | −0.24 | −0.20 |
   | Yards per play | +0.06 ± 0.02 | +0.09 | +0.14 |

   A team's spread from game to game moved toward real as well: yards per play 1.20
   (real 1.19, step 6 1.14), total yards 83.7 (83.7, 80.5), first downs 4.76 (4.69,
   4.57), points 9.91 (9.89, 9.79). No team average moved by more than its noise.

   `check` with two seeds, per game: real, then step 6's code and step 7's.

   | Per game | Real | Before | After |
   |----------|-----:|-------:|------:|
   | Classifier AUC: games | – | 0.66 | 0.67 |
   | Classifier AUC: drives | – | 0.58 | 0.59 |
   | Classifier AUC: plays | – | 0.63 | 0.63 |
   | Game total points, sd | 14.0 | 13.6 | 13.9 |
   | Winning margin, sd | 13.9 | 14.1 | 14.1 |
   | Correlation of the two teams' points | +0.01 | −0.04 | −0.01 |
   | Yards per play, sd | 0.85 | 0.83 | 0.89 |
   | Rush and pass plays in regulation | 120.4 | 122.5 | 122.8 |
   | Drives | 21.0 | 21.5 | 21.6 |
   | Turnovers | 2.39 | 2.44 | 2.52 |

   The box scores are in the table at the top: the AUC fell from 0.57 to 0.55, and the
   spreads of totals and margins are 13.6 and 14.3 (real 14.0 and 14.0).

   The step is kept. Scoring now follows the lines as real scoring does and spreads
   around them as much, and the box-score AUC fell. The `check` AUCs moved within their
   noise: the two seeds gave 0.659 and 0.678 for games (step 6: 0.661 and 0.653), and
   what gives games away is unchanged (seconds per play at normal tempo, plays,
   timeouts in the last two minutes). Some measures got a little worse:
   - The two teams' yards per play move together: +0.14 against +0.06 real (step 6
     +0.09). So do yards per attempt and per carry, and sacks per dropback. The shared
     conditions act on every play. In real games something seems to pull the other
     way, perhaps softer defence against a team that trails. Total yards, which count
     for more in fantasy points, moved toward real.
   - Game to game, yards per play in `check` spread a little more than in real games:
     0.89 against 0.85 (step 6 0.83). Per team, over all of 2021–26, they match: 1.20
     against 1.19.
   - In `check`, 0.09 more turnovers and 0.14 more drives a game. Neither moved in the
     box-score runs (2.48 turnovers a game in both) or over all of 2021–26 (10.69
     drives a team against 10.71), so this is noise.

   The QualityMap now plays 40,000 games instead of 20,000, about 70 seconds. The
   average edge in the 2025–26 replays stays −0.04. Not added: an officiating crew
   factor (gap 4).

Steps 1–3 came first because they fix how the data are read and how the clock runs.
Every extra play also adds to the handicap in step 6, and the handicap in turn adds
plays. Step 4 needs the clean timeout data from step 1.

### Phase 2: who calls what (team and coach tendencies) (done)

Measured with `python -m scrimmage teams` (see the top), and each step also with `check`,
the box scores and the known gaps, as in phase 1b. Before phase 2 the engine gave each
team only a pass lean and a pace. Replaying 2021–26 that way (each half-season with the
habits of the other half; 192 team-seasons) shows which habits real teams carry from one
half of a season to the other, and how much of each the engine reproduced. Pass rates
are over the engine's pass-or-run model in the same situation, and fourth downs over its
fourth-down model. Differences are in percentage points unless marked.

| Habit | Real teams differ (sd) | Reliability of half a season | Share reproduced before phase 2 | After step 1 | Slope after step 1 | After step 2 | Slope after step 2 | After step 3 | Slope after step 3 | After step 4 | Slope after step 4 | After step 5 | Slope after step 5 | After step 6 | Slope after step 6 | After step 7 | Slope after step 7 | After step 8 | Slope after step 8 | After step 9 | Slope after step 9 | After step 10 | Slope after step 10 | After step 11 | Slope after step 11 | After step 12 | Slope after step 12 |
|-------|-----------------------:|-----------------------------:|--------------------------------:|-------------:|-------------------:|-------------:|-------------------:|-------------:|-------------------:|-------------:|-------------------:|-------------:|-------------------:|-------------:|-------------------:|-------------:|-------------------:|-------------:|-------------------:|-------------:|-------------------:|-------------:|-------------------:|-------------:|-------------------:|-------------:|-------------------:|
| Pass rate over expected | 4.0 | 0.75 | 0.54 | 0.52 | 1.35 | 0.77 | 0.99 | 0.76 | 1.02 | 0.74 | 1.02 | 0.74 | 1.01 | 0.76 | 0.99 | 0.74 | 1.05 | 0.79 | 1.04 | 0.79 | 1.00 | 0.81 | 1.05 | 0.80 | 1.02 | 0.78 | 1.02 |
| – early downs, within 8 points | 4.8 | 0.63 | 0.47 | 0.49 | 1.06 | 0.75 | 0.92 | 0.75 | 0.99 | 0.71 | 0.95 | 0.73 | 0.93 | 0.76 | 0.95 | 0.70 | 0.99 | 0.84 | 1.05 | 0.82 | 0.94 | 0.81 | 1.00 | 0.80 | 0.98 | 0.79 | 1.00 |
| – third and fourth downs, within 8 | 4.0 | 0.49 | 0.22 | 0.18 | – | 0.64 | 1.01 | 0.61 | 1.03 | 0.69 | 1.08 | 0.66 | 1.01 | 0.62 | 0.94 | 0.65 | 0.87 | 0.68 | 0.92 | 0.66 | 0.99 | 0.64 | 0.90 | 0.63 | 0.96 | 0.65 | 0.99 |
| – inside the opponent's 20 | 7.0 | 0.64 | 0.26 | 0.25 | – | 0.62 | 1.06 | 0.61 | 1.10 | 0.59 | 0.98 | 0.60 | 1.18 | 0.59 | 1.11 | 0.59 | 1.13 | 0.66 | 1.17 | 0.62 | 1.07 | 0.66 | 1.04 | 0.63 | 1.13 | 0.63 | 1.10 |
| – against each defence, outside the late windows | 1.7 | 0.24 | – | – | – | – | – | – | – | – | – | – | – | – | – | 0.50 | – | 1.21 | 0.93 | 1.19 | 0.85 | 1.27 | 0.96 | 1.17 | 0.85 | 1.09 | 0.80 |
| No-huddle share | 8.4 | 0.93 | 0.01 | 0.88 | 1.06 | 0.89 | 1.05 | 0.91 | 1.05 | 0.90 | 1.05 | 0.90 | 1.05 | 0.90 | 1.04 | 0.91 | 1.04 | 0.90 | 1.06 | 0.89 | 1.05 | 0.92 | 1.04 | 0.90 | 1.05 | 0.93 | 1.03 |
| – within 8 points | 8.6 | 0.94 | 0.01 | 0.90 | 1.04 | 0.90 | 1.04 | 0.91 | 1.03 | 0.92 | 1.03 | 0.90 | 1.04 | 0.91 | 1.03 | 0.92 | 1.03 | 0.91 | 1.04 | 0.90 | 1.04 | 0.93 | 1.02 | 0.92 | 1.03 | 0.93 | 1.02 |
| – behind by 9+ | 9.0 | 0.59 | −0.03 | 0.85 | 0.88 | 0.80 | 0.98 | 0.89 | 0.97 | 0.85 | 0.97 | 0.87 | 0.92 | 0.85 | 0.90 | 0.90 | 0.96 | 0.86 | 0.87 | 0.83 | 0.94 | 0.88 | 0.96 | 0.84 | 0.96 | 0.91 | 0.97 |
| Seconds between snaps, huddled | 1.0 s | 0.80 | 0.51 | 0.85 | 0.99 | 0.83 | 0.99 | 0.85 | 0.97 | 0.81 | 0.99 | 0.83 | 0.99 | 0.82 | 1.01 | 0.83 | 0.97 | 0.83 | 0.98 | 0.82 | 1.00 | 0.83 | 0.98 | 0.84 | 0.97 | 0.83 | 1.00 |
| – no huddle | 2.5 s | 0.56 | −0.02 | 0.63 | 1.04 | 0.57 | 0.89 | 0.64 | 0.90 | 0.65 | 0.88 | 0.67 | 0.97 | 0.75 | 1.13 | 0.67 | 0.90 | 0.63 | 0.94 | 0.68 | 1.07 | 0.67 | 0.88 | 0.68 | 0.84 | 0.68 | 0.96 |
| Shotgun share, within 8 points | 11.6 | 0.91 | −0.01 | 0.02 | – | 0.03 | – | 0.01 | – | 0.89 | 1.05 | 0.89 | 1.04 | 0.89 | 1.04 | 0.89 | 1.05 | 0.88 | 1.05 | 0.89 | 1.05 | 0.88 | 1.05 | 0.89 | 1.05 | 0.89 | 1.05 |
| Fourth downs: goes for it over expected | 2.5 | 0.43 | 0.02 | −0.01 | – | −0.02 | – | 0.72 | 0.85 | 0.74 | 0.90 | 0.74 | 0.89 | 0.70 | 0.99 | 0.76 | 0.93 | 0.76 | 1.13 | 0.76 | 1.02 | 0.75 | 0.94 | 0.76 | 0.89 | 0.76 | 0.82 |
| – outside the end of each half | 2.9 | 0.47 | – | – | – | – | – | 0.73 | 1.03 | 0.66 | 0.95 | 0.69 | 0.83 | 0.66 | 1.02 | 0.71 | 0.94 | 0.74 | 1.05 | 0.76 | 1.01 | 0.78 | 1.01 | 0.74 | 0.91 | 0.71 | 0.83 |
| Shotgun over expected: dropbacks | 6.7 | 0.91 | – | – | – | – | – | – | – | 0.91 | 1.00 | 0.90 | 1.01 | 0.90 | 1.00 | 0.89 | 1.01 | 0.89 | 1.01 | 0.91 | 1.01 | 0.89 | 1.01 | 0.90 | 1.01 | 0.89 | 1.01 |
| – runs | 15.1 | 0.90 | – | – | – | – | – | – | – | 0.91 | 1.00 | 0.92 | 0.99 | 0.90 | 0.99 | 0.90 | 1.00 | 0.90 | 1.00 | 0.92 | 0.99 | 0.90 | 0.99 | 0.90 | 1.00 | 0.90 | 0.99 |
| Play-action over expected (dropbacks) | 4.2 | 0.69 | – | – | – | – | – | – | – | 0.81 | 0.85 | 0.78 | 0.88 | 0.77 | 0.84 | 0.78 | 0.87 | 0.75 | 0.84 | 0.78 | 0.87 | 0.78 | 0.83 | 0.80 | 0.84 | 0.79 | 0.86 |
| 11 personnel over expected | 12.5 | 0.94 | – | – | – | – | – | – | – | 0.87 | 1.08 | 0.86 | 1.08 | 0.87 | 1.08 | 0.87 | 1.08 | 0.86 | 1.08 | 0.87 | 1.08 | 0.86 | 1.09 | 0.87 | 1.08 | 0.86 | 1.08 |
| 12 personnel over expected | 8.6 | 0.90 | – | – | – | – | – | – | – | 0.89 | 1.01 | 0.88 | 1.01 | 0.89 | 1.02 | 0.88 | 1.01 | 0.89 | 1.01 | 0.89 | 1.01 | 0.88 | 1.02 | 0.89 | 1.01 | 0.89 | 1.02 |
| 21 personnel over expected | 8.9 | 0.97 | – | – | – | – | – | – | – | 0.95 | 1.02 | 0.96 | 1.01 | 0.95 | 1.03 | 0.94 | 1.04 | 0.94 | 1.03 | 0.95 | 1.02 | 0.94 | 1.03 | 0.95 | 1.02 | 0.95 | 1.02 |
| 13 personnel over expected | 4.0 | 0.89 | – | – | – | – | – | – | – | 0.89 | 1.01 | 0.88 | 1.02 | 0.89 | 1.00 | 0.89 | 0.99 | 0.90 | 0.99 | 0.88 | 1.01 | 0.90 | 0.98 | 0.89 | 1.00 | 0.89 | 1.00 |
| Sacks over expected (dropbacks) | 1.2 | 0.42 | – | – | – | – | – | – | – | 0.27 | 0.79 | 0.45 | 0.78 | 0.40 | 0.68 | 0.46 | 0.85 | 0.50 | 0.91 | 0.49 | 0.75 | 0.51 | 0.94 | 0.52 | 0.89 | 0.49 | 1.00 |
| Scrambles over expected | 2.2 | 0.75 | – | – | – | – | – | – | – | 0.02 | – | 0.79 | 0.91 | 0.80 | 1.00 | 0.83 | 0.93 | 0.79 | 0.97 | 0.78 | 0.96 | 0.79 | 0.92 | 0.80 | 0.94 | 0.79 | 0.96 |
| Throws at or behind the line over expected | 2.8 | 0.57 | – | – | – | – | – | – | – | 0.03 | – | 0.66 | 0.93 | 0.68 | 0.87 | 0.68 | 0.85 | 0.63 | 1.00 | 0.63 | 0.88 | 0.70 | 0.95 | 0.66 | 0.92 | 0.63 | 0.95 |
| – third and fourth down, 7 or more to go | 3.3 | 0.33 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | 0.20 | – | 0.48 | 0.84 | 0.44 | 0.87 | 0.46 | 0.75 |
| Deep throws (20+ yards) over expected | 1.5 | 0.44 | – | – | – | – | – | – | – | 0.05 | – | 0.49 | 1.03 | 0.48 | 0.80 | 0.56 | 1.28 | 0.41 | 0.78 | 0.47 | 0.85 | 0.46 | 0.85 | 0.47 | 0.79 | 0.53 | 0.89 |
| – third and fourth down, 7 or more to go | 2.9 | 0.28 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | 0.41 | – | 0.46 | 0.59 | 0.53 | 0.95 | 0.59 | 0.78 |
| Run strength, offence (quality on runs) | 0.12 | 0.48 | – | – | – | – | – | – | – | – | – | 0.53 | 1.06 | 0.58 | 1.15 | 0.54 | 1.10 | 0.55 | 1.16 | 0.52 | 1.36 | 0.46 | 1.53 | 0.54 | 1.40 | 0.46 | 1.33 |
| – runs against each defence | 0.09 | 0.27 | – | – | – | – | – | – | – | – | – | 0.54 | 1.14 | 0.63 | 1.02 | 0.60 | 1.25 | 0.58 | 1.22 | 0.55 | 0.99 | 0.68 | 1.36 | 0.59 | 1.39 | 0.57 | 1.30 |
| Third downs converted over expected | 2.7 | 0.26 | – | – | – | – | – | – | – | – | – | 0.94 | 1.18 | 0.94 | 1.32 | 0.78 | 1.36 | 0.76 | 1.52 | 0.74 | 1.11 | 0.95 | 1.27 | 0.86 | 0.99 | 0.83 | 1.27 |
| Plays per drive | 0.25 plays | 0.30 | – | – | – | – | – | – | – | – | – | 0.51 | 0.58 | 0.72 | 0.82 | 0.42 | 1.18 | 0.48 | 1.29 | 0.51 | 1.28 | 0.64 | 0.99 | 0.62 | 1.03 | 0.52 | 0.98 |

Shares carry standard errors of 0.01 to 0.07 and slopes of 0.03 to 0.17 (the sack row's
0.15 to 0.6); a slope is left out where the engine's teams barely differ. Step 2's to step
10's columns average two seeds, and step 11's and step 12's four; one seed moves a share by up to 0.07
and a slope by up to 0.15 (the fourth-down shares by 0.09, the sack slope by 0.3; in steps 8
and 9 the deep-throw share by 0.15 and 0.19, in step 10 the fourth-down shares by 0.22, and
in step 11 the third-and-long shares and that of runs against each defence by up to 0.4,
and in step 12 the share of third downs converted by up to 0.4 and the deep third-and-long share by
0.3).
The two rows for
third and fourth down with 7 or more to go came with step 10 (in shares of those
dropbacks), with their step 9 columns measured the same way on step 9's replays. Their
shares carry standard errors of 0.12 to 0.31 and their slopes of 0.17 to 0.6. Step 9's
engine gave its teams nothing of their own there beyond their habits elsewhere, so its
teams barely differed and their slopes are left out; step 10's deep-throw slope averages
0.36 and 0.82. The last four rows came with
step 6, with their step 5 columns measured the same way on step 5's replays (two seeds):
run strength is in the units of quality (step 6 below), third downs in points and plays per
drive in plays. Their shares carry standard errors of 0.07 to 0.28 and their slopes of 0.2
to 0.5 (third downs up to 1.0); the run rows' slopes moved by up to 0.3 between seeds. Step
7's slopes for third downs and plays per drive are from one seed each: in the other, the
engine's teams barely differed; step 8's for plays per drive too. Step 9's for plays per
drive averages 0.64 and 1.92, step 10's 0.65 and 1.33, and step 10's for run strength 2.11
(± 2.1: in that seed the engine's teams barely differed) and 0.95. Step 11's for plays per
drive averages 1.30, 0.88, 1.19 and 0.74, and for runs against each defence 1.89 (± 1,500:
in that seed the engine's teams barely differed), 0.70, 1.35 and 1.61. From step 9 the run
rows are read as `models.run_strength` reads them now (phase 2 step 9): real teams differ
by 0.135 and 0.096 that way, with
reliabilities of 0.48 and 0.26. The defence row came with
step 8: the pass rate over expected of the offences each defence faced, outside the late
windows, with its step 7 column measured the same way on step 7's replays. Real defences
differ by 1.7 points (± 0.3). Step 7's engine gave its defences no habit of their own, so
they differed by chance alone, and the 0.50 it reproduced came from the offences on their
schedules; its share carries a standard error of 0.4 (one seed's of step 8 up to 1.7). The
look rows came with step
4 (play-action over 2022–26, personnel over 2021–25, the seasons with the data; in shares of
each kind of play). Before it the engine drew plays without regard to their look, so its
teams' looks differed by chance alone, as the shotgun row shows. The ending rows came with
step 5 (in shares of dropbacks); their step 4 column replays step 4's way of drawing plays
on step 5's models. From step 2 the pass rows are over the engine's new pass-or-run model,
over which real teams differ by about as much (step 2 below). Before phase 2:

- The pass lean reproduced about half of real teams' lasting pass rates, and it was
  played too timidly (slope 1.49). Teams also differ by situation beyond their overall
  lean: on third and fourth down, and inside the 20, the engine reproduced a fifth to a
  quarter. Pass rates in the last two minutes of the first half, and when ahead or
  behind by 9 or more, carry over between half-seasons too (reliability about 0.3), but
  too few plays make the engine's share there too noisy to judge (±0.1 to ±1).
- Across the league, real offences pass 2.4 points more than the pass-or-run model
  expects on third and fourth down within 8 points, and 0.7 less on early downs. The
  engine follows its model there (+0.1 and +0.2 to +0.4), so it passes too rarely on
  third and fourth down and a little too often on early downs.
- No-huddle use is nearly all habit: half a season predicts the other half almost
  perfectly. The engine had none of it (its teams differed by 0.4 points, real ones by
  8.4), and none of the no-huddle pace.
- Shotgun use is as much a habit (11.6 points, reliability 0.91). The engine draws plays
  without regard to formation, so it has none of it.
- Fourth downs: real teams go for it more or less often than the model by 2.5 points
  (reliability 0.43), and the engine has none of it. Two-point tries over expected
  differ by 1.6 ± 0.6 points, but half-seasons are too short to tell a lasting habit
  from chance.

1. **Tempo.** Done. Real teams' tempo habits, on 2021–26 snaps outside the end of each
   half, measured as above (sd of the lasting part across half-seasons):
   - Going to the line without a huddle, as a shift in log-odds over the engine's model
     of the offence's choice, on first to third down: sd 1.07 (reliability 0.86). Within
     8 points 1.17, down 9 or more 0.99; the two correlate 0.87, so the habit when
     trailing is 0.74 of the usual one plus a small part of its own (sd 0.5).
   - Seconds before a snap, against the league that season in the same score group:
     huddled sd 1.0 (reliability 0.80), no huddle 2.4 (0.53). The two paces barely go
     together (correlation 0.13), but a team that hurries often also hurries faster
     (0.41 between the no-huddle shift and the no-huddle pace).

   The engine now plays each team's no-huddle shift, outside the end of each half, as a
   shift to the offence's choice. It adds each team's pace to the time between snaps
   (`teams.team_tempo`; `simulate` takes `hurry`, `hurry_behind`, `pace` and
   `hurry_pace`). Each habit is shrunk toward the league with the spread between real
   teams above as its prior. Penalties now record whether the offence hurried to the
   line: real flags were on no-huddle snaps 12.4% of the time, and the engine had
   recorded none. The QualityMap prices the tempo habits too, with a squared term for
   each, since scoring bends when a habit is far from the league's. Two league-tempo
   teams now land 0.04 points under their line (0.24 with straight lines only), and two
   very fast or very slow ones within about 0.3.

   Results (table above; `check` and the box scores in the tables at the top):
   - No-huddle use: the engine's teams now differ by 7.4 points (real 8.4) and reproduce
     0.88 of real teams' lasting habits, against a reliability of 0.93, at a slope of
     1.06. Down 9 or more they reproduce 0.85, more than that figure's own reliability
     (0.59), because the trailing habit leans on the team's no-huddle use at every score.
   - Paces: huddled, 0.85 (from 0.51) at a slope of 0.99; no huddle, 0.63 (from −0.02)
     at 1.04. Both beat their reliability because the engine measures each team against
     the league in the same situation.
   - No-huddle use by score outside the late windows now matches real games when ahead
     or tied too: 5.3–5.4% ahead and 5.8–6.1% tied (real 5.0% and 5.6%; step 7 5.9–7.1%).
   - How the two teams' no-huddle use moves together in a game: −0.10 (real −0.03,
     before −0.35). Plays and pass shares barely moved (−0.55 and −0.43; real −0.47
     and −0.31).
   - `check` AUCs (two seeds): games 0.66 and 0.62 (step 7: 0.66 and 0.68), drives 0.59
     and 0.58, plays 0.63 and 0.62. Box scores did not move beyond noise. Gaps 1 and 2
     did not move beyond noise either: 122.4 rush and pass plays in regulation (real
     120.4).
   - The engine is no slower.
2. **Pass rate by situation.** Done, in three parts.
   - **The league.** The logistic pass-or-run model and its hand-made terms are replaced
     by boosted trees, as for the engine's other decisions (`models.PASS_COLUMNS`): the
     quarter, the seconds left in the half and the game, the margin, both sides'
     timeouts, down, distance, field position, whether the offence went to the line
     without a huddle, and urgency, the margin over the square root of the minutes left
     in the game. Fitted on two seasons and tested on the next (2024, 2025 and 2026), its
     log loss is 0.527 against the logistic model's 0.552, and 0.365 against 0.423 in
     the last five minutes of the game. A richer logistic model got to 0.544; 120 rounds
     of trees, or trees stacked on the logistic model, did no better than these 60. On
     third down in the last two minutes before the half real offences throw 81% of the
     time: the boosted model says 82%, the logistic said 91%. Over 2021–26 the engine
     now passes 0.4 points less often than real offences on third and fourth down within
     8 points (2.3 before), and as often on early downs (about 1 point more before).
     Late cells it still misses, out of sample: down 9–16 from 5:00 to 2:00 of the
     fourth quarter, real offences throw 94% and the model says 90%; in the last two
     minutes, up 1–8 they throw 21% and the model says 26%, up 17 or more 8% and 16%
     (122 plays).
   - **Each team's habits by situation.** Measured as for tempo, in log-odds over the
     new model, on 2021–26 (sd of the lasting part across half-seasons). On early downs
     outside the opponent's 20, sd 0.21 (reliability 0.68). In every other situation a
     team's habit follows its early-down one and adds a part of its own: early downs
     inside the 20 1.2 times as strongly (± 0.15) plus a part with an sd of 0.25; third
     and fourth downs 1.15 (± 0.17) plus 0.34; the last two minutes of the first half
     1.15 (± 0.19) plus 0.34; the last five minutes of the game and overtime 0.6
     (± 0.15) plus 0.29. The engine plays each team's habit in each of these five
     situations (`teams.team_pass`; `simulate` takes `pass_lean`, `lean_red_zone`,
     `lean_third`, `lean_half_end` and `lean_game_end`). The five are fitted together,
     each team's at once, with these spreads as priors.
   - **Game plans.** Real teams' pass rates over the model also move from game to game
     beyond chance, by 4.0 points (sd) around each team's own habit: about 0.2 in
     log-odds. In the engine they moved by chance alone. The line explains almost none
     of it (it correlates 0.08 with the expected margin and 0.13 with the total: 0.2
     points of pass rate a point of total), and the two teams in a game barely move
     together (0.05). Each offence now draws its game plan on early downs, in the red
     zone and on third and fourth down: a shift with an sd of 0.2 in log-odds
     (`models.PLAN_SD`). The team habits are fitted along with each game's plan, in
     turns until both settle (four rounds), so that a few games with an unusual plan do
     not count as a habit. Weighting each play down instead shrank the habits by
     situation too far (slopes of 1.19 on third and fourth down and 1.34 in the red
     zone). Step 8 found that the line explains more of the game plan than this: about
     a seventh of its variance beyond chance. These correlations were with each game's
     observed pass rate, which chance dilutes (step 8 below).

   The QualityMap prices the pass habits as it does the tempo ones (42 terms). Two
   league-style teams land 0.08 points over a 22.5–22.5 line. Two that both pass 0.4
   log-odds more than the league everywhere (about two sd: 42.7 dropbacks a team against
   37.0) land 0.34 under it, and two that pass 0.4 less 0.14 over. Two that pass 0.6
   less on third down land 0.34 over, and two that pass 0.5 less in the red zone 0.24
   over.

   Results (two seeds of `teams`; the table above; `check` and the box scores in the
   tables at the top). Pass rates over the new model:

   | Pass rate over expected | Real teams differ (sd) | Reliability of half a season | New model alone | After step 2 | Slope after step 2 |
   |-------------------------|-----------------------:|-----------------------------:|----------------:|-------------:|-------------------:|
   | All snaps | 4.2 | 0.77 | 0.52 | 0.77 | 0.99 |
   | – early downs, within 8 points | 4.9 | 0.63 | 0.55 | 0.75 | 0.92 |
   | – third and fourth downs, within 8 | 4.2 | 0.51 | 0.22 | 0.64 | 1.01 |
   | – inside the opponent's 20 | 6.8 | 0.63 | 0.30 | 0.62 | 1.06 |
   | – last 2:00 of the first half | 5.2 | 0.40 | 0.12 | 0.68 | 0.99 |
   | – last 5:00 of the game | 4.2 | 0.37 | – | 0.48 | 0.97 |
   | – ahead by 9+ | 5.9 | 0.31 | 0.16 | 0.54 | – |
   | – behind by 9+ | 4.1 | 0.27 | 0.57 | 0.63 | – |

   "New model alone" is one seed with the new pass-or-run model and step 1's single
   lean. The last two rows carry standard errors of 0.13 to 0.3.
   - Each team's pass habits are now played at the right strength in every situation
     (slopes 0.92 to 1.06; step 1's single lean was played at 1.35). The engine
     reproduces 0.62 to 0.77 of real teams' lasting habits on early downs, third and
     fourth downs, in the red zone and before the half: as much as each figure's own
     reliability, or more.
   - The two teams' pass shares in a game: −0.34 (real −0.31 ± 0.02, step 1 −0.43).
     Game plans did a good part of it: without them −0.39. Pass rates now spread between
     games more as in real ones: in `check`, a game's pass rate has an sd of 5.5 points
     (real 6.1, step 1 5.0).
   - Box scores: the classifier can no longer tell them from real ones (AUC 0.51, real
     against real 0.52; step 1 0.56), because pass volume now moves from game to game
     more as it does in real games.
   - `check` AUCs (three seeds): games 0.63 to 0.67 (step 1: 0.62 and 0.66), drives
     0.58, plays 0.62 and 0.63: no change beyond noise. Nor in gaps 1 and 2: 122.4 rush
     and pass plays in regulation (real 120.4). Tempo habits are reproduced as after
     step 1.
   - The engine is about 10% slower (2,000 games in 5.7–6.1 seconds).
   - Still open: the late cells the model misses (above), and the total's small pull on
     the game plan, which the engine leaves out.
3. **Fourth downs and two-point tries by head coach.** Done. Measured on 2021–26 as
   shifts in log-odds over the engine's own models: going for it on fourth down (against
   punting or kicking a field goal; 22,131 calls) and going for two after a touchdown
   (7,777), by head coach and team (nflverse's `home_coach` and `away_coach`).
   - **A fourth-down habit belongs to the coach with the team.** Across half-seasons a
     team's habit has an sd of 0.46 (reliability 0.43). The same coach with the same team
     carries it from season to season just as strongly, and without fading: covariance
     0.22 a season apart and 0.21 two to five apart (± 0.03). The next coach of the team
     inherits none of it (0.01 ± 0.02), and the eight coaches who led two teams over
     2021–26 took none of it with them (−0.01 ± 0.02). Outside the last two minutes of
     the first half, the last five of the game and overtime, the pair's habit has an sd
     of 0.54. In those late windows half a season shows no lasting habit (covariance
     −0.02 ± 0.08), but seasons do: the late habit follows the usual one at 0.45 of its
     strength plus a part of its own (sd 0.28). One shift serves the whole field: the
     habit on fourth and 1–2 correlates 0.97 with the one on longer fourth downs, the one
     in the offence's own half 0.63 with the one at the opponent's 31–50, and that one
     0.76 with the one inside the 30. The extremes: Dan Campbell's Lions +1.1 (where the
     model says one fourth down in five, about two in five), Nick Sirianni's Eagles +0.8,
     Bill Belichick's Patriots −1.0 (one in twelve).
   - **Two-point tries** are too few for half a season to show a habit (reliability
     0.04), but the same coach with the same team carries one from season to season: sd
     0.33 (covariance 0.11 ± 0.035). The team may keep some of it under the next coach
     (0.04 ± 0.03), and a coach may take some to a new team (0.07 ± 0.05): too uncertain
     to use.
   - **The data.** nflverse lists interim head coaches for 2021–23 but not for 2024: it
     gives Robert Saleh for all of the Jets' 2024 season (Jeff Ulbrich from week 6) and
     Dennis Allen for all of the Saints' (Darren Rizzi from week 10).
     `realdata.INTERIM_COACHES` corrects those two. Changes during 2025 and 2026 are
     taken as nflverse lists them.

   The engine plays each head coach's habits with the team (`teams.team_calls`;
   `simulate` takes `go`, `go_late` and `two_point`), measured on all of the pair's games
   (in `teams` all but the half replayed, before it and after; in `check` the seasons the
   engine is fitted on). Each is shrunk toward the league with the spreads above as
   priors, the usual and the late fourth-down habit fitted together; a coach new to the
   team plays the league's. Fitted this way on the other games, the habits predict real
   calls they have not seen at the right strength: a slope in log-odds of 0.99 ± 0.07
   outside the late windows (17,482 calls), 0.73 ± 0.24 in them (4,649) and 1.13 ± 0.30
   on two-point tries (3.8 standard errors from none).

   Reading the habits back from simulated games found a bias in the engine. Its
   fourth-down model is fitted on fourth downs without a flag before the snap, but the
   engine turns 6.6% of the plays it calls into such flags, so its offences went for it
   0.6 points less often than the model says (−0.05 in log-odds), whatever their habit.
   It now asks for a play 1 / (1 − 0.066) times as often, and with no habits goes for it
   as the model does.

   The QualityMap prices the new habits as it does the others (54 terms). Two
   league-style teams land 0.09 points under a 22.5–22.5 line, two that go for it 0.8
   more than the league (0.36 more late) 0.07 under, two that go 0.8 less 0.19 under, and
   two-point habits of ±0.5 within 0.11.

   Results (two seeds of `teams`; the table above; `check` and the box scores in the
   tables at the top):
   - Fourth downs: the engine reproduces 0.73 of real teams' lasting habit within a
     season outside the late windows (the two seeds 0.81 and 0.64), at a slope of 1.03,
     and 0.72 over all fourth downs (before 0.02) at 0.85: the late windows, where half a
     season shows no lasting habit, pull that slope down. Both beat the reliability of
     half a season (0.43 and 0.47), since each habit is measured on the pair's other
     seasons too. Measured across seasons instead, the engine reproduces 0.73 to 0.92
     outside the late windows (slopes 0.95 and 1.11). Two-point tries last too little
     within a season to measure there.
   - `check` AUCs (three seeds): games 0.60 to 0.67, drives 0.57 to 0.58, plays 0.63; box
     scores 0.49 to 0.55 (four seeds). No change beyond noise. The engine punts 7.54
     times a game (step 2 7.66, real 7.31) and tries 3.94 field goals (3.84, real 4.09),
     each nearer real by about two standard errors; it goes for it on 3.02 fourth downs a
     game (3.01, real 3.07).
   - How the two teams in a game move together: plays −0.55, pass share −0.36, first
     downs −0.20 (step 2 −0.54, −0.34 and −0.19).
   - Two pass rows moved by chance. The last two minutes of the first half reproduce 0.50
     (step 2 0.68): one run moves this share by about 0.07, and the quality map moves how
     strongly a replay reads the lean back (by about 0.005 per unit of lean). Replays on
     five quality maps fitted with the flag fix read the lean back at 0.126 per unit, on
     eight fitted without it at 0.133 (± 0.003 and 0.002); played alone, with every other
     habit random, the engine plays the lean identically with and without the fix (0.132
     and 0.133). The last five minutes of the game reproduce 0.42 at a slope of 0.72
     (step 2 0.48 and 0.97); its slope ranges from 0.7 to 1.6 between seeds.
   - The engine is no slower (2,000 games in 5.7–5.9 seconds).
   - Still open: changes of head coach during 2025 and 2026 that nflverse may not list;
     and a coach who has just joined a team plays the league's habits until the team's
     games show the coach's own.
4. **Shotgun, play-action and personnel.** Done. A snap's look: whether the offence lines up
   in the shotgun, whether a dropback is play-action, and the offence's personnel by backs
   and tight ends (11, 12, 21, 13 or another grouping).
   - **The data.** The formation is in the play-by-play. Play-action comes from FTN's
     charting, published from 2022, and personnel from nflverse's participation data,
     published after each season (2026's is not out yet). Joined on game and play, they
     give the play-action of 94,873 of the 115,672 dropbacks of 2021–26 the engine draws
     from, and the personnel of 167,618 of its 191,180 dropbacks and runs
     (`realdata.read_looks`; `scripts/fetch_nflverse.py 2021 2026 participation ftn`).
   - **Looks change how plays turn out.** Against the other plays of the same draw window, a
     play-action dropback gains 0.93 yards more, with 0.9 more air yards, a 4.1 points
     higher chance of gaining 20 yards or more, and a completion rate 2.9 points lower. A
     dropback from the shotgun gains 0.83 yards less, with 1.2 fewer air yards and a
     completion rate 3.7 points higher. Runs from 11 personnel gain 0.19 yards more, from
     12 personnel 0.28 less. So a team's looks are part of what its plays gain, not only of
     how its play-by-play reads.
   - **Real teams' habits.** Measured as the others are, in log-odds over the mix of looks
     among the real plays each snap draws from, and over the league's shift in the
     situation (below), on 2021–26: the sd of the lasting part across half-seasons, with the
     reliability of half a season in brackets.

     | Look | Dropbacks | Runs |
     |------|----------:|-----:|
     | Shotgun | 0.83 (0.92) | 0.81 (0.91) |
     | Play-action | 0.36 (0.66) | – |
     | 12 personnel, against 11 | 0.81 (0.90) | 0.62 (0.84) |
     | 21 personnel | 1.68 (0.92) | 1.74 (0.91) |
     | 13 personnel | 1.41 (0.84) | 1.55 (0.86) |
     | Other groupings | 1.24 (0.86) | 1.52 (0.87) |

     A team's habits on dropbacks and on runs go together (correlations 0.78 to 0.97), but
     each gets its own. In shares of plays over the league's (the table above), teams'
     shotgun use differs by 6.7 points (sd) on dropbacks and 15.1 on runs, play-action by
     4.2 and 11 personnel by 12.5. In raw shares, run-pass options (2.6 points, reliability
     0.76), screens (2.0, 0.58) and motion before the snap (8.6, 0.84) are habits too; the
     engine does not model them yet.
   - **The league by situation.** Looks also move with the situation, beyond the mix in the
     windows (which split plays by down, distance and field position, not by score or
     tempo). Without a huddle, offences line up in the shotgun more on dropbacks (in
     log-odds, +0.45 within 8 points, +1.05 down 9 or more, +1.22 in the late windows), and
     down 9 or more they use less play-action (−1.03). In the first quarter they use heavier
     personnel (+0.20 to +0.34 for each grouping against 11), and huddled in the late windows
     a little less play-action (−0.21). These shifts (`models.look_beta`) are fitted in ten
     situations (huddled or not; the first quarter within 8 points, later within 8, down 9
     or more, up 9 or more, and the late windows), within team-seasons so that a team's
     habits do not count as the situation's. The league's level is then refitted so that a
     league-style team lines up as the league does: 7.1% of the engine's 2025 plays with no
     habits are in 21 personnel, against 7.0% of real ones.
   - **Habits follow the head coach.** As with fourth downs (step 3), a season's look habits
     carry to the coach's other seasons with the team, and a new coach keeps little of
     them. The slope of a season's habit on the pair's other seasons (137 to 165 pairs,
     ± 0.07): shotgun 0.76 on dropbacks and 0.79 on runs, play-action 0.68, 12 personnel
     0.62 and 0.60, 21 personnel 0.73 and 0.74, 13 personnel 0.51 and 0.38, other groupings
     0.68 and 0.80. Groupings with tight ends carry least: they follow the roster more than
     the coach. A season whose data lacks a tag (personnel in 2026, play-action in 2021)
     plays the coach's habit with the team over its other seasons, times these slopes
     (`teams.LOOK_CARRY`).

   The engine now draws each snap's look first, then the play. Among the real plays the
   snap draws from (its window), a look is picked in proportion to how many of them have it,
   times the exponential of the league's shift in the situation plus the offence's habit,
   and then a play of that look from the window (`Pool.draw_looks`). The second play drawn
   for team strength has the same look, so that quality does not change a team's looks.
   Plays of a season that lacks a tag are given one, drawn from plays alike in kind, down,
   distance, field zone, formation and tempo that have it (`models.impute_looks`), so that
   every window mixes looks as the seasons with data do. Only 147 of the 191,180 real plays
   have a look that the window they would be drawn from lacks.

   Each team's habits are fitted as the league's are, on its own plays (`teams.team_looks`;
   `simulate` takes `looks`): eleven shifts in log-odds (shotgun, play-action and the four
   groupings against 11 on dropbacks; the same without play-action on runs), shrunk toward
   the league with the spreads above as priors. A team's looks also move from game to game
   beyond chance: within a half-season, each game's count of a look around the team's habit
   has 1.6 to 3.2 times the variance chance alone would give it (2022–25). Fitted as if
   every play were independent, half a season counted for too much: in the replays the
   habits were played too strongly (slopes of 0.93 to 0.95 for the shotgun, 0.79 for
   play-action). Each play now counts as 1/2.5 of an independent one
   (`models.LOOK_DISPERSION`).

   The QualityMap prices the looks as it does the other habits (98 terms). Two league-style
   teams land 0.07 points under a 22.5–22.5 line. Two that line up in the shotgun 0.8 more
   than the league (in log-odds, about one sd) land 0.09 under, two that do 0.8 less 0.15
   under, and two with play-action habits of ±0.4 within 0.06. Personnel is priced least
   well: two that use 21 personnel 1.7 more than the league (one sd) land 0.34 over, two
   with one sd more of 12 and 13 personnel 0.12 over, and two with one sd less of each 0.17
   under (6,000 games each, ± 0.09).

   Results (two seeds of `teams`; the table above; `check` and the box scores in the tables
   at the top):
   - The engine reproduces 0.91 of real teams' lasting shotgun habits, on dropbacks and on
     runs, at slopes of 1.00 (before: none of them). Personnel: 0.87 to 0.95 at slopes of
     1.01 to 1.08 (11 personnel, the grouping the others are measured against, 1.08).
     Play-action: 0.81 at a slope of 0.85, the one habit still played too strongly. Its own
     shift is played at the right strength: regressing real teams' play-action on what their
     play-action habit predicts and on what their shotgun and personnel habits imply (79% of
     dropbacks under center are play-action, 11% of those from the shotgun; 2023–25), the
     first takes a coefficient of 0.97 and the second 0.79. Teams that line up in the
     shotgun more also use play-action from it more than the league does.
   - Across the league the engine lines up as real 2025–26 offences did: shotgun on 81.3% of
     dropbacks (real 81.4%) and 39.5% of runs (38.9%), play-action on 23.3% of dropbacks
     (23.1%), 21 personnel on 7.0% of plays (6.9%). By situation (`check` prints them) the
     shares are within about 2 points, but for two. Without a huddle 79% of plays are in 11
     personnel, against 74%: real offences used 11 personnel less in 2025 (58.8% of plays,
     against 60.5% to 64.2% in 2021–24; without a huddle 74.4% against 76.2% to 82.2%). The
     engine pools 2021–26, and each team's habits measured on the season replayed take most
     of the overall drop (59.6%) but not the one without a huddle. And without a huddle 64%
     of runs are from the shotgun, against 68%.
   - Quality now compares two plays of the same look. Within a look plays differ less, so a
     unit of quality moves a team's points about 6% less (in the QualityMap, 19.2 points a
     unit against 20.4), and the edge that holds league-style teams to the 2025–26 lines is
     −0.058 on average over four maps (step 3 −0.050). In the box scores sacks (2.51 a team;
     step 3 2.45, real 2.38), interceptions (0.79; 0.77, real 0.72) and the completion rate
     (63.5%; 63.8%, real 64.4%) moved a little away from real, and in `check` punts (7.75 a
     game over three seeds; step 3 7.54, real 7.31) and field-goal tries (3.84; 3.94, real
     4.09). Replaying 2025–26 six times with the same seeds, with the look draws and without
     them, the engine punts 7.70 and 7.66 times a game (± 0.06), tries 3.85 and 3.90 field
     goals and takes 5.00 sacks either way: most of these moves are chance.
   - `check` AUCs (three seeds): games 0.63 to 0.66, drives 0.57 to 0.59, plays 0.63; box
     scores 0.52 to 0.54 (four seeds). No change beyond noise. How the two teams in a game
     move together: plays −0.55, pass share −0.37, first downs −0.20 (step 3 −0.55, −0.36
     and −0.20).
   - The engine is no slower: timed one after the other on the same machine, 2,000 games
     take 7.1 to 8.1 seconds (step 3's code 7.2 to 8.5) and the QualityMap 100 seconds (96).
     Fitting the models takes 34 seconds instead of 14: the league's look shifts are fitted
     on every play.
   - Still open: run-pass options, screens and motion; personnel in 2026 comes only from
     earlier seasons, until nflverse publishes it; a team's looks have habits but no game
     plan that moves them from game to game; play-action from the shotgun by team (above);
     and the league's drift in personnel.
5. **Team by team, and how dropbacks end.** Done. The drive and play classifiers were run on
   each team's games, and 34 of each offence's figures compared with its simulated games, on
   2025–26 replayed twice as `check` does, with step 4's code.
   - **The classifiers find no team.** Trained on one offence's games at a time, the drive
     classifier scores 0.52 on average (sd 0.04 between teams) and the play classifier 0.53
     (sd 0.04), against 0.50 (sd 0.05 and 0.06) for one simulated replay against another. No
     team stands out beyond that. This found a leak in the classifier: with drives and plays
     split into folds at random, it was tested on games it had seen part of and could tell
     them by their own run of scores and clock. Per team, one simulated replay against another
     then scored 0.82 at the play level. The folds now keep each game's rows together (see the
     top; `benchmark.classifier_test`).
   - **The figures find how dropbacks end.** Each offence's figures over its games (rates,
     yards per play, how drives end), real against simulated, each with its standard error
     over games and net of the league's gap. Across teams these z-scores have an sd of 1 by
     chance, as two simulated replays give. Five figures strayed well beyond it, and all five
     are about how dropbacks end: the scramble rate (sd of z 3.0), throws at or behind the
     line (2.4), air yards (1.8), the sack rate (1.5) and throws of 20 yards or more (1.4).
     Pass rates were at chance (0.7). The engine picked a play after its look, and the play
     brought its ending with it, so every team's dropbacks ended about as the league's did.
     Real teams' scramble rates differ by 2.2 points (sd), the engine's by 0.6, and the two
     did not go together (correlation −0.13): LAR scrambled on 1.4% of dropbacks and the
     engine's LAR on 5.5%, NE on 9.5% and the engine's 4.8%. Summed over the 34 figures,
     LAR strayed most (187, where chance gives about 32), then SF (109), PIT (100) and DET
     (95).
   - **Real teams' habits.** A dropback ends in one of five ways: a throw 1–19 yards
     downfield (59.0% of 2021–26 dropbacks), a throw at or behind the line (19.4%), one of
     20 yards or more (10.3%), a sack (6.5%) or a scramble (4.9%). Air yards are recorded on
     all but 4 of the 2021–26 passes. Measured as the looks are, in log-odds against a short
     throw, over the mix among the window's real plays of the same look and over the league's
     shift in the situation (below), on 2021–26: the sd of the lasting part across
     half-seasons, with the reliability of half a season in brackets.

     | Ending | Share of dropbacks | Real teams differ: sd (reliability) |
     |--------|-------------------:|------------------------------------:|
     | Thrown at or behind the line | 19.4% | 0.21 (0.57) |
     | Thrown 20 yards or more | 10.3% | 0.18 (0.46) |
     | Sack | 6.5% | 0.24 (0.44) |
     | Scramble | 4.9% | 0.56 (0.77) |

     A team that is sacked more also scrambles more (the lasting parts correlate 0.60), and
     one that throws more at or behind the line also throws more deep (0.35). Unlike looks,
     these habits need no allowance for games that move together. Fitted as if every
     dropback were independent and shrunk with these spreads as priors, one half predicts
     the other at slopes of 0.93 to 1.09, and within a half-season each game's count of an
     ending has 0.97 to 1.09 times the variance chance alone gives it. So no game plan moves
     them from game to game.
   - **The league by situation.** Endings move with the situation beyond the windows' mix,
     as looks do (`models.ending_beta`, fitted in the same ten situations, within
     team-seasons). Without a huddle offences throw less often at or behind the line (−0.19
     to −0.52 in log-odds); down 9 or more and huddled they are sacked more (+0.12) and
     scramble more (+0.11); up 9 or more they throw more at or behind the line (+0.17).

   The engine now picks how a dropback ends between its look and its play. Among the
   window's plays of that look, an ending is picked in proportion to how many of them ended
   that way, times the exponential of the league's shift in the situation plus the offence's
   habit, and then a play of that look and ending (`Pool.draw_looks`). The second play drawn
   for team strength has the same ending as well as the same look, so that strength does not
   change how a team's dropbacks end. Each team's habits are fitted as the league's are, on
   its own dropbacks (`teams.team_endings`; `simulate` takes `endings`), with the spreads
   above as priors (`models.ENDING_SD`). With no habits, the engine's dropbacks end as real
   2025–26 ones did: 59.1% short throws (real 59.0%), 19.2% at or behind the line
   (19.0%), 10.2% deep (10.3%), 6.4% sacks (6.5%) and 5.1% scrambles (5.3%). The
   QualityMap prices the ending habits as it does the others (114 terms). Over two map
   seeds, two league-style teams land 0.04 points under a 22.5–22.5 line, and pairs whose
   ending habits are one sd from the league's (each way, alone, or sacked and scrambling
   more or less together) within 0.18 of it (± 0.06). The map's level moves by about 0.2
   points between seeds (league-style teams land 0.25 under with one and 0.17 over with the
   other): with 27 habits it fits 54 squared terms, which make its centre less certain.

   - **A unit of strength is worth fewer points.** Before, strength could turn a sack into a
     completion; now it picks between two plays that ended the same way. So a unit of
     strength moves a team's points less: 15.9 points in the QualityMap, against 19.2 after
     step 4 and 20.2 when phase 1b step 7 sized the draws for what the line doesn't know.
     Those draws are in units of strength, so they had lost about a fifth of their points.
     They are now 0.10 and 0.13 (were 0.08 and 0.10), worth about 1.6 points a team each,
     as sized. Every 2021–26 regular-season game replayed twice with its line, two seeds:

     | | Real | Step 7 | Step 5, draws as they were | Step 5, draws scaled |
     |-|-----:|-------:|---------------------------:|---------------------:|
     | A team's points around its line, sd | 9.06 ± 0.12 | 9.17 | 8.93 | 9.10 |
     | Game total points, sd | 13.74 ± 0.27 | 13.91 | 13.47 | 14.01 |
     | Winning margin, sd | 14.12 ± 0.25 | 13.99 | 14.10 | 14.09 |
     | Correlation of the two teams' points | −0.027 ± 0.029 | −0.005 | −0.045 | −0.006 |
     | Game totals on the total line (slope) | 0.95 ± 0.08 | 0.99 | 1.05 | 1.04 |

     How the two teams' deviations from their lines covary moves too much between seeds to
     tell the two apart (from −1.3 to 5.5; real 3.6).
   - **The line and the ending.** Real offences' endings move a little with the line,
     beyond the team's habit. Within a team-season, per point of a team's implied total
     (which moves from game to game by 2.6 points, sd), in points of each ending's share of
     dropbacks:

     | Per point of implied total | Real 2021–26 | Step 4 | Step 5 |
     |----------------------------|-------------:|-------:|-------:|
     | Sacks | −0.13 ± 0.03 | −0.24 | −0.11 |
     | Scrambles | +0.05 ± 0.03 | +0.10 | +0.02 |
     | Thrown at or behind the line | −0.20 ± 0.05 | +0.07 | +0.08 |
     | Thrown 20 yards or more | +0.11 ± 0.03 | −0.12 | −0.13 |

     (Simulated: the 2025–26 replays, ± 0.03 to 0.06.) Step 4's engine cut sacks for a
     favoured team twice as fast as real games do; step 5's follows real games. Throws at or
     behind the line and deep throws move the wrong way in both: in the engine they move
     only with the game script (a favoured team leads more often, and leading offences throw
     more at or behind the line), while real offences throw less at or behind the line and
     more often deep when the line favours them more than usual. Over the usual swing in a
     team's line that is about 0.6 points of share.

   Results (two seeds of `teams`; the table above; `check` and the box scores in the tables
   at the top):
   - The engine reproduces 0.79 of real teams' lasting scramble habits (before: none) at a
     slope of 0.91, 0.66 of their throws at or behind the line (none) at 0.93, 0.49 of their
     deep throws (none) at 1.03, and 0.45 of their sack habits (0.27, through team strength)
     at 0.78. Each is about its reliability or more. Sacks reproduce least and their slope
     moves most: real teams' lasting sack habits differ by only 1.2 points of dropbacks, and
     four runs gave slopes of 0.62 to 1.09.
   - Team by team, on the same 2025–26 replays: summed over the 34 figures, the teams
     stray 41 on average (58 before; chance 30). LAR's distance fell from 187 to 88, PIT's
     from 100 to 26, NE's from 91 to 33. Each ending figure is now at chance (sd of z 0.75 to
     0.98; real and simulated teams' scramble rates correlate 0.95). What strays most now:
     runs stopped at or behind the line (sd of z 1.6: real teams differ by 3.2 points of
     runs, simulated ones by 1.2), plays per drive (1.4) and third-down conversions (1.3).
   - Across the league, by situation (`check` prints them), endings are within about a point
     of real 2025–26 games. On third down 12.5% to 12.8% of the engine's dropbacks (three
     seeds) are thrown at or behind the line, against 13.7%.
   - `check` AUCs (three seeds): games 0.64 to 0.67 (step 4: 0.63 to 0.66), drives 0.58 to
     0.59, plays 0.61 (0.63 with folds split at random; see the top). No change beyond noise.
     The engine takes 4.71 sacks a game (step 4 about 5.0, real 4.76), punts 7.68 times
     (7.75, real 7.31) and tries 3.90 field goals (3.84, real 4.09). Gaps 1 and 2 did not
     move: 122.5 rush and pass plays in regulation (real 120.4). How the two teams in a game
     move together: plays −0.53, pass share −0.37, first downs −0.18 (step 4 −0.55, −0.37
     and −0.20).
   - Box scores (four map seeds): AUC 0.52 to 0.54, as in step 4. Sacks 2.40 a team (step 4
     2.51, real 2.38). The completion rate (63.2%; step 4 63.5%, real 64.4%) and yards per
     attempt (6.91; 6.94, real 7.12) moved a little the other way: strength now picks
     between two plays that ended the same way, so the edge that holds teams to their lines
     (−0.07 on average over four maps, about 1.1 points, as before) comes out of completions
     and yards instead of sacks.
   - The engine is no slower: timed one after the other on the same machine, 2,000 games
     take 6.9 to 7.3 seconds (step 4's code 6.8 to 7.3), and fitting the models 36 seconds
     (35).
   - Still open: how a defence makes dropbacks end (its pass rush) beyond the line, and the
     line's pull on throws at or behind the line and deep (above). Scrambles and sacks follow
     the quarterback (phase 3). The figures teams now differ on most beyond chance are
     about running and sustaining drives (step 6).
6. **Runs and drives by team.** Done. Runs stopped at or behind the line differ between real
   teams well beyond chance (above), and so do plays per drive and third-down conversions.
   Which of these last from one half of a season to the other, and do they belong to the
   team's calls (where it runs) or to its strength?
   - **They last, and they are strength.** On 2021–26, measured as the habits are (192
     team-seasons, each against the rest of the league that season; run figures over the
     mix among the window's real plays, first downs over the league's rate at the same down,
     distance and zone), with the share of each that the engine reproduced (`teams`, seed 0;
     ± 0.1 to 0.3):

     | Figure | Real teams differ: sd (reliability) | Per sd of the team's line: real | Step 5's engine | Share reproduced: step 5 | Step 6 |
     |--------|------------------------------------:|--------------------------------:|----------------:|-------------------------:|-------:|
     | Runs stopped at or behind the line | 2.3 points of runs (0.40) | −1.4 | −1.0 | 0.27 | 0.38 |
     | Runs of 10 yards or more | 1.4 points (0.26) | +0.8 | +0.5 to +0.7 | 0.30 | 0.39 |
     | Yards per run (capped at 25) | 0.30 (0.41) | +0.23 | +0.17 to +0.19 | 0.49 | 0.56 |
     | Dropbacks: first down or touchdown | 2.9 points (0.53) | +2.8 | +2.5 | 0.94 | 0.97 |
     | Third downs converted | 2.8 points (0.28) | +2.9 | +1.9 to +2.3 | 0.83 | 0.97 |
     | Plays per drive | 0.25 (0.30) | +0.18 | +0.15 to +0.16 | 0.40 | 0.66 |
     | First downs per drive | 0.22 (0.57) | +0.20 | +0.17 | 0.76 | 0.84 |

     The line is each team's implied points, whose lasting part differs by 2.7 points
     between teams; the engine's slopes are its two replays. Where a team runs lasts too: how
     often it runs outside the tackles (sd 5.3 points of runs, reliability 0.62) and up the
     middle (7.0, 0.65), from nflverse's run location and gap. But it barely goes with how
     well the team runs: the lasting parts of the outside share and the stuffed runs
     correlate +0.12, of the middle share and either about 0. How well a team runs is one
     thing: its stuffed runs go with its runs of 10 or more (−0.64) and its yards a run
     (−0.83), and all three with its line (yards a run +0.74). Plays per drive go with the
     stuffed runs (−0.68) and with the line (+0.72); first downs on dropbacks and third downs
     follow the line almost entirely (0.98 and about 1).
   - **Strength on runs, in the engine's units.** The engine plays an offence's strength q by
     drawing a second real play of the same look for a snap and keeping the better one with
     probability q. The better of two ranks two thirds of the way up the plays they came
     from, against half for one, so a play run with strength q ranks q / 6 above the middle
     on average. A real run's rank among the real runs the engine would draw for its snap
     thus measures the strength it was run with: 6 × (rank − ½) (`models.run_strength`). Real
     offences' strength on runs differs by 0.12 (reliability 0.48): 0.09 of it goes with the
     line (per sd; correlation 0.76), 0.08 lies beyond. Real defences' (the runs against
     them) differs by 0.09 (0.27): 0.07 with the line against them (0.82), 0.05 beyond. A
     team's strength on runs on offence and on defence are unrelated (−0.01). Step 5's engine
     played runs with half of each offence's quality, which the line sets: 0.06 to 0.07 per
     sd of the line on offence and 0.03 to 0.04 on defence, and next to nothing beyond it.
   - **Each team's run edge and run stop.** `teams.team_runs` measures how much better each
     offence's runs turned out than the engine plays them from each game's line and both
     teams' styles (its run edge), and how much worse the runs against each defence (its
     run stop). The two are found together, so that an offence is not credited with the
     defences it met, and each is shrunk toward the league by how much real teams differ:
     0.075 for both, about the lasting sd of each beyond the engine's line part (0.08 and
     0.09, ± 0.02). Half a season shows a sixth of that, so a half-season's edges are shrunk
     by about three quarters. The engine adds the offence's run edge to its quality on runs
     and takes off the defence's run stop. The QualityMap prices both, so each team still
     scores what its line expects: a run edge of 0.1 is worth 0.66 points a game (a unit of
     quality 15.8). Edges and pricing are found together, as the edge itself lowers the
     quality the line leaves the team. As with the other habits, `teams` measures them on
     the other half of each season and `check` on the season replayed.
   - Results (two seeds of `teams`; the habit table above; `check` and the box scores in the
     tables at the top):
     - The engine reproduces 0.58 of real offences' lasting strength on runs (step 5 0.53)
       at a slope of 1.15, and 0.63 of real defences' (0.54) at 1.02. Plays per drive: 0.72
       (0.51) at a slope of 0.82 (0.58). Third downs did not move (0.94 ± 0.27). In the
       figures above (seed 0): stuffed runs 0.38 (0.27), runs of 10 or more 0.39 (0.30),
       yards per run 0.56 (0.49), first downs per drive 0.84 (0.76). On offence most of the
       gain is the part that goes with the line, which step 5's engine played too weakly
       across teams (now 0.07 per sd of the line, from 0.065; real 0.09). Little of what
       lies beyond the line comes through, shrunk as it is.
     - Team by team, on 2025–26 replayed as `check` does (habits from the season itself;
       the 34 figures of step 5): the teams stray 38 on average (41 before; chance about 30).
       Plays per drive went from an sd of z of 1.45 to 1.07, third downs from 1.31 to 1.13,
       and stuffed runs from 1.62 to 1.50. Stuffed runs still stray most: the engine's teams'
       rates differ by 1.3 points of runs, real teams' by 3.2. A team that runs well is
       stopped behind the line less often than keeping the better of two plays gives it.
     - `check` AUCs (three seeds): games 0.61 to 0.66 (step 5: 0.64 to 0.67), drives 0.570 to
       0.578 (0.580 to 0.586), plays 0.598 to 0.606 (0.606 to 0.608). The known gaps did not
       move: 122.3 to 122.6 rush and pass plays in regulation (real 120.4). Box scores (four
       map seeds): AUC 0.53 to 0.55 (step 5 0.52 to 0.54).
     - The other habits moved within noise. The deep-throw slope read 0.80 on both seeds
       (step 5 1.03 on both), within the ± 0.2 that each carries. The engine is no slower.
   - **The line, within a season and across teams.** Measuring the line's part turned up two
     things the engine gets wrong beyond runs (step 7):
     - From game to game within a team's season, the engine follows the line harder than
       real teams do. Per point of the team's implied total, step 5's engine moved its yards
       a run by 0.068 (real 0.050 ± 0.007), its stuffed runs by −0.41 points (−0.22 ± 0.06)
       and its dropbacks' first-down rate by 1.08 points (0.61 ± 0.06). A run edge is the
       team's for the season and does not change this: strength on runs moves 0.030 per
       point in both engines (real 0.019).
     - Across teams it follows the lasting line too weakly: per sd of the line, dropbacks
       2.5 points of first downs (real 2.8), third downs 1.9 to 2.3 (2.9), plays per drive
       0.15 (0.18). And real teams beat their lines in proportion to them: per sd of a
       team's lasting line, it scored 0.96 ± 0.14 points a game more than its lines said
       (the line in one half of the season against points over the line in the other). The
       betting lines of 2021–26 put good and bad teams too close together, and the engine,
       held to each game's line, does too.
     - Step 7 found both to be hindsight: the lines learn during each season, and measured
       forward neither shows (step 7 below).
7. **How the line plays out.** Done. Step 6 found real teams beating their lines in
   proportion to them, and following each game's line less than the engine from game to
   game. Before giving each team a strength of its own, step 7 asked whether either could
   have been known before the game. Neither could. What the engine does get wrong is how a
   team's strength shows: in how its plays end more than in how far they go.
   - **Nothing the line missed, looking forward.** Each team's points over its line in weeks
     4–18 of 2021–26, against what was known before the game (per point, with standard
     errors clustered by team-season):

     | Known before the game | Points over the line, per point |
     |-----------------------|--------------------------------:|
     | The game's line | +0.06 ± 0.05 |
     | The offence's points over its lines in earlier weeks | −0.06 ± 0.06 |
     | The defence's points allowed over its lines in earlier weeks | −0.11 ± 0.06 |
     | The line's move from the team's earlier lines | +0.12 ± 0.09 |

     The engine, held to each game's line, gives the same +0.06 for the line, and about 0 for
     the rest. A team that has beaten its lines does not go on beating them, and a line that
     has moved is not behind. Step 6's finding came from looking back. In weeks 1–9 teams
     beat their lines by 1.6 ± 0.2 points per sd of their lines in weeks 10–18, but in weeks
     10–18 by 0.02 ± 0.25 per sd of their lines in weeks 1–9 (the engine 0.24 and 0.25, ±
     0.3). The lines had caught up: a team's late lines stood 0.30 points higher for each
     point it had beaten its early ones by. A team's lines over a whole season know more than
     any one of them did, and early in a season good teams beat lines that had not yet
     learned how good they were.
   - **The game-to-game part too.** Split each game's line into the offence's season level
     (its average line), the opponent's defence's (the average line against it) and the
     game's own part (sds 2.7, 1.7 and 2.0 points). Real points move 1.25 per point of the
     offence's level, 1.37 of the defence's and 0.25 of the game's own part (± 0.06, 0.09,
     0.08); step 6's engine 1.05, 0.82 and 1.07. But the game's own part carries the lines'
     learning: per point of it, real teams scored 1.35 points under their line in weeks 1–6,
     0.89 under it in weeks 7–12 and 0.04 under it in weeks 13–18 (± 0.14), when the engine
     follows it as real teams do. So step 6's finding that real teams follow the line less
     from game to game is hindsight too, and no reason to change the engine.
   - **How strength shows.** Pooled over every 2021–26 game, which needs no hindsight (the
     line is known before each game), points follow the line alike in real games and the
     engine. The way there does not. Step 6's engine raised a team's completion rate by 1.04
     points per point of its line (real 0.57 ± 0.06) and cut its giveaways by 0.10 per 100
     plays (real 0.04 ± 0.01). Fewer giveaways meant fewer drives in games with high lines:
     −0.09 per point of a team's own line and −0.11 per point of its opponent's (real −0.04
     and −0.05, ± 0.01). Keeping the better of two plays changed how a play ended as often as
     how far it went, while real strength shows more in how far plays go.
   - **The change.** A second play that ends differently from the first now replaces it only
     part of the time (`models.play_end`: the ball kept, an incomplete pass, or the ball
     lost; `GameModel.swap_complete` and `swap_turnover`). It is 0.3 of the time between a
     play that keeps the ball and an incompletion, and 0.15 when either is a turnover. Plays
     that end alike are kept as before. A unit of quality is now worth 8.4 points a game
     instead of 15.9, so the QualityMap gives each line about twice the quality, and runs,
     which keep the ball either way, would follow the line twice as hard. So designed runs
     now get a quarter of the offence's quality instead of half (`models.RUN_QUALITY`),
     plus its run edge, less the defence's run stop. The three were set together on every
     2021–26 game replayed with its line and the league's habits (one seed each; ± about
     0.04 on completions, 0.007 on giveaways and 0.0016 on runs):

     | Completion share, turnover share, run quality | A unit of quality (points) | Completion rate, per point (points) | Giveaways per 100 plays, per point | Strength on runs, per point |
     |----------------------------------------|---------------------------:|------------------------------------:|-----------------------------------:|----------------------------:|
     | Real | – | +0.57 ± 0.06 | −0.042 ± 0.009 | +0.027 ± 0.002 |
     | 1, 1, ½ (step 6) | 15.9 | +1.22 | −0.105 | – |
     | 0.35, 0.25, ½ | 10.7 | +0.66 | −0.057 | – |
     | 0.3, 0.2, ½ | 10.3 | +0.54 | −0.047 | – |
     | 0, 0, ½ | 8.1 | −0.01 | −0.019 | – |
     | 0.3, 0.2, 0.3 | 8.9 | +0.58 | −0.055 | +0.033 |
     | **0.3, 0.15, ¼** (0.24 here) | 8.5 | +0.63 | −0.042 | +0.027 |
     | 0.27, 0.12, 0.24 | 8.1 | +0.56 | −0.040 | +0.026 |

     With the league's habits the engine's teams follow the line in completions a little
     harder than with their own (step 6: +1.22 against +1.04 below). With a smaller unit,
     the draws of what the line doesn't know were sized again on the same games (two
     seeds): 0.155 for each offence's form and 0.23 for shared conditions
     (from 0.10 and 0.13), about 1.3 and 1.9 points. Game totals then spread 13.8 and 13.6
     points (real 13.7), winning margins 14.2 and 13.8 (14.1) and a team's points around its
     line 9.1 and 9.0 (9.1).
   - **Results** (`teams`, two seeds each; per point of a team's own line, and of its
     opponent's in brackets):

     | Per point of the line | Real | Step 6 | Step 7 |
     |-----------------------|-----:|-------:|-------:|
     | Points | +1.02 [−0.06] | +1.06 [+0.01] | +1.01 [−0.03] |
     | Completion rate (points) | +0.57 [+0.06] | +1.04 [+0.19] | +0.51 [+0.02] |
     | Interceptions per 100 passes | −0.045 [+0.024] | −0.118 [−0.024] | −0.030 [0.000] |
     | Lost fumbles per 100 plays | −0.017 [+0.008] | −0.030 [−0.004] | −0.011 [0.000] |
     | Giveaways per 100 plays | −0.042 [+0.036] | −0.102 [−0.006] | −0.039 [+0.014] |
     | Drives | −0.042 [−0.051] | −0.094 [−0.109] | −0.039 [−0.054] |
     | Seconds per drive | +1.36 [+0.01] | +2.61 [+0.50] | +1.43 [−0.02] |
     | First downs per drive | +0.065 [+0.015] | +0.077 [+0.026] | +0.062 [+0.013] |
     | Yards per play | +0.125 [+0.019] | +0.144 [+0.040] | +0.140 [+0.017] |
     | Plays per drive | +0.054 [+0.024] | +0.070 [+0.036] | +0.041 [+0.020] |
     | Rush and pass plays | +0.35 [−0.01] | +0.19 [−0.25] | +0.19 [−0.11] |
     | Seconds per play (possession) | −0.04 [−0.11] | +0.11 [−0.09] | +0.04 [−0.10] |
     | Strength on runs | +0.027 [+0.003] | +0.031 [+0.005] | +0.027 [+0.004] |
     | Pass rate over the model (points) | +0.82 [+0.18] | +0.38 [+0.06] | +0.34 [+0.03] |

     Standard errors on the real figures: ± 0.05 on points and plays, ± 0.06 on the
     completion rate, ± 0.016 on interceptions, ± 0.006 on lost fumbles, ± 0.009 on
     giveaways and drives, ± 0.2 on seconds per drive, ± 0.003 to 0.006 on first downs per
     drive, yards per play and plays per drive, ± 0.02 on seconds per play, ± 0.002 on runs
     and ± 0.07 on the pass rate (± 0.05 for the opponent's line). The engine's are about
     half as large. Completions, giveaways, drives and
     the time a drive takes now follow the line as real ones do, and the opponent's line
     costs a team half as many plays (−0.11; real −0.01). Over all games the engine's level
     moved toward real too: completion rate 64.9% (step 6 64.0%, real 65.3%), giveaways 1.97
     per 100 plays (2.02, real 1.94), points 22.4 a team (22.1, real 22.6). Two things are
     still off. A strong offence's plays go further than real ones (yards per play +0.140 a
     point, real +0.125), and its drives take fewer plays (+0.041, real +0.054): keeping the
     better of two plays by its yards favours long gains, where real strength shows more in
     sustaining drives. And real teams with high lines run more plays (+0.35 a point; the
     engine +0.19) and pass more than the pass-or-run model expects (+0.82 points of pass
     rate a point; the engine +0.34, from its strength alone): their game plans follow the
     line (step 8).
   - Elsewhere (`check` and the box scores in the tables at the top; the habit table above):
     - `check` AUCs (three seeds): games 0.61 to 0.64 (step 6: 0.61 to 0.66), drives 0.572 to
       0.576 (0.570 to 0.578), plays 0.592 to 0.606 (0.598 to 0.606). Box scores (four map
       seeds): AUC 0.52 to 0.54 (0.53 to 0.55). Turnovers came to real (2.39 a game; step 6
       2.52, real 2.39), and so did the spread of drives a game (sd 3.0 to 3.1; step 6 3.2 to
       3.4, real 3.1).
     - Habits: strength on runs is reproduced 0.54 on offence (step 6 0.58) at a slope of
       1.10, and 0.60 on defence (0.63) at 1.25. Plays per drive came through less, 0.42
       (0.72), and third downs 0.78 (0.94), each ± 0.15 to 0.28: the lasting part of plays
       per drive goes with the line, which the engine now follows a quarter too weakly in
       plays per drive (above). The other habits moved within noise.
     - Team by team, on 2025–26 replayed as `check` does (one seed, as in step 6): the teams
       stray 40 on average against a chance level of 35 (step 6 38 against 32).
     - Gap 3 (two seeds): the two teams' yards per play now move together as in real games
       (+0.05 and +0.07; real +0.06 ± 0.03; step 6 +0.14 and +0.15). Their plays (−0.55 and
       −0.54; step 6 −0.53, real −0.47) and first downs (−0.23 and −0.22; −0.18 and −0.20,
       real −0.15) did not come closer.
     - `models.run_strength` reads a run's quality back at about 0.94 of what the engine
       played (+0.8 reads +0.77, −0.4 reads −0.36), as it did before step 7: the engine's run
       edges read back about 6% short. The test of that read-back now replays 2,400 games
       instead of 800, as 800 left it to chance (3 seeds of 21 missed, before step 7 too).
     - The engine is no slower: timed in turn, twice each, step 6's code took 6.8 to 7.3
       seconds for 2,000 games and step 7's 6.9 to 7.6, and fitting 34 to 35 seconds both.
8. **Game plans follow the line.** Done. Step 7 found real offences passing more than the
   pass-or-run model expects the higher their line: 0.82 points of pass rate per point of
   it on early and third downs outside the late windows (± 0.07), where the engine gave
   0.34, from its strength alone. Split as in step 7, it followed the offence's season
   level (0.93 a point) and the game's own part (0.66 ± 0.06; the engine −0.03). Each
   game's plan now follows its line, and each defence has a pass habit of its own.
   - **The line.** Per point of a team's line (the points it implies for the team), in
     log-odds over the model, with each offence's habit for the season fitted alongside,
     and outside the late windows each defence's too (2021–26, 191,180 plays):

     | Situation | Own line | Opponent's line | Own, over `PASS_SLOPE` |
     |-----------|---------:|----------------:|-----------------------:|
     | Early downs outside the opponent's 20 | +0.037 ± 0.004 | +0.001 ± 0.003 | 0.037 |
     | Early downs inside it | +0.045 ± 0.009 | +0.009 ± 0.008 | 0.038 |
     | Third and fourth down | +0.056 ± 0.008 | +0.022 ± 0.008 | 0.048 |
     | Last 2:00 of the first half | +0.045 ± 0.010 | −0.011 ± 0.009 | 0.039 |
     | Last 5:00 of the game | +0.022 ± 0.010 | +0.006 ± 0.007 | 0.036 |

     Divided by the slope each situation's habit follows the early-down one by
     (`teams.PASS_SLOPE`: 1, 1.2, 1.15, 1.15 and 0.6), they agree with one value, 0.039 ±
     0.003 (chi² 2.2 on 4 degrees of freedom): about 0.8 points of pass rate per point of
     the line on early downs. So the line moves a team's plan as a habit does. Outside the
     late windows together, the opponent's line adds 0.004 ± 0.003.
   - **Known before the game.** Unlike step 7's points, this is not hindsight. Measured
     forward as in step 7 (weeks 4–18, against what was known before the game), a team's
     pass rate over the model rose 0.63 ± 0.06 points per point its line had moved from its
     earlier lines, and 0.00 ± 0.06 per point its opponent's had. The game's own part of the
     line moved it 0.64, 0.63 and 0.62 points a point in weeks 1–6, 7–12 and 13–18 (±
     0.12), where points showed the lines' learning.
   - **Defences.** The offences a defence faces pass more or less than the model expects
     beyond their own habits, outside the late windows: a lasting sd of 0.11 in log-odds
     (about 1.9 points of pass rate), with half a season showing 0.39 of it (for offences'
     own habits 0.19 and 0.67, measured the same way). A little goes with the team's own
     offence: per point of its offence's line, the offences its defence faces pass 0.16 to
     0.24 points more (correlations 0.13 and 0.21, in even and odd weeks), and 1.9 points
     remain beyond it.
   - **Habits and plans beyond the line.** Without the line's part, a team's lasting
     early-down habit spreads 0.175 ± 0.012 in log-odds (0.215 with it), so `LEAN_SD` goes
     from 0.21 to 0.18. The habits in the other situations follow it by 1.16, 1.16, 0.86
     and 0.79 (± 0.20 to 0.26) with parts of their own of 0.26 to 0.35: within noise of
     before, so `PASS_SLOPE` and `PASS_OWN_SD` stay. Each game's plan, beyond chance, spreads
     3.7 points (0.19 in log-odds; 4.0 and 0.21 with the line's part): the line explains
     about a seventh of its variance, which step 2 missed by comparing the line with each
     game's observed pass rate, diluted by chance. Beyond chance, the two teams' plans in a
     game correlate 0.15 ± 0.09.
   - **The change.** `teams.game_plans` adds the line's part to each offence's pass habits
     in all five situations: 0.039 × `PASS_SLOPE` × its implied points over 22.4 (the mean
     of 2025–26, the pass-or-run model's seasons; 2021–26 22.3). Outside the late windows
     it adds the habit of the defence it faces too (`pass_against`, a new team habit with a
     prior sd of 0.11). `team_pass` measures the habits beyond the line: it fits each
     offence's habits, each game's plan and each defence's habit in turn, four rounds
     (sixteen land within 0.0005). `replay` and `team_runs` play each game with its plans,
     and the QualityMap prices them. Measured without lines, the habits keep the line's
     part, and are replayed with `plan_line=0`. `models.PLAN_SD` goes from 0.2 to 0.19.
   - **Results** (`teams`, two seeds; per point of a team's own line, and of its opponent's
     in brackets):

     | Per point of the line | Real | Step 7 | Step 8 |
     |-----------------------|-----:|-------:|-------:|
     | Pass rate over the model (points) | +0.82 [+0.18] | +0.34 [+0.03] | +0.80 [+0.05] |
     | Dropback share (points) | +0.26 [+0.46] | −0.19 [+0.26] | +0.29 [+0.31] |
     | Clock running after the play (points) | −0.14 [−0.16] | −0.03 [−0.12] | −0.20 [−0.17] |
     | Rush and pass plays | +0.35 [−0.01] | +0.19 [−0.11] | +0.26 [−0.04] |
     | Plays in normal times | +0.31 [−0.04] | +0.20 [−0.11] | +0.25 [−0.05] |
     | Seconds per play (possession) | −0.04 [−0.11] | +0.04 [−0.10] | +0.00 [−0.10] |
     | Points | +1.02 [−0.06] | +1.01 [−0.03] | +1.00 [−0.01] |
     | Completion rate (points) | +0.57 [+0.06] | +0.51 [+0.02] | +0.48 [−0.04] |
     | Interceptions per 100 passes | −0.045 [+0.024] | −0.030 [0.000] | −0.038 [+0.002] |
     | Giveaways per 100 plays | −0.042 [+0.036] | −0.039 [+0.014] | −0.027 [+0.014] |
     | Drives | −0.042 [−0.051] | −0.039 [−0.054] | −0.025 [−0.041] |
     | Seconds per drive | +1.36 [+0.01] | +1.43 [−0.02] | +1.10 [−0.09] |
     | Yards per play | +0.125 [+0.019] | +0.140 [+0.017] | +0.138 [+0.011] |
     | Plays per drive | +0.054 [+0.024] | +0.041 [+0.020] | +0.038 [+0.019] |

     Standard errors on the real figures: ± 0.07 on the pass rate (± 0.05 for the opponent's
     line), ± 0.07 on the dropback share, ± 0.05 on the clock and on plays, ± 0.04 on plays
     in normal times, ± 0.02 on seconds per play, and as in step 7 on the rest; the engine's
     are a half to two thirds as large. A team's pass rate now follows its line as real ones
     do, and so do its share of dropbacks and how often its plays stop the clock. A team
     with a high line runs more plays (+0.26 a point; step 7 +0.19, real +0.35), and its
     opponent's line now costs it almost none (−0.04; step 7 −0.11, real −0.01). Giveaways
     and drives now follow the line less than real ones (−0.027 and −0.025 a point; real
     −0.042 and −0.042), probably because teams with high lines now score their lines partly
     by passing more, so the QualityMap gives them less of the quality that cuts giveaways.
   - Elsewhere (`check` and the box scores in the tables at the top; the habit table above):
     - `check` AUCs (three seeds): games 0.61 to 0.65 (step 7: 0.61 to 0.64), drives 0.567 to
       0.577 (0.572 to 0.576), plays 0.600 to 0.606 (0.592 to 0.606). Box scores (four map
       seeds): AUC 0.52 to 0.53 (0.52 to 0.54), and no mean moved beyond noise.
     - Habits: the pass rate over expected is reproduced 0.79 (step 7 0.74), early downs
       within 8 points 0.84 (0.70), third and fourth downs 0.68 (0.65) and the red zone 0.66
       (0.59), at slopes of 0.92 to 1.17. The late windows moved within noise (± 0.16 to
       0.28). The new defence row is reproduced 1.21 ± 0.44 at a slope of 0.93, where step
       7's 0.50 came from chance and schedules alone. Deep throws came through less, 0.41
       (step 7 0.56), but its two seeds gave 0.48 and 0.34, a spread as wide as the change.
       The other habits moved within noise.
     - Team by team, on 2025–26 replayed as `check` does (one seed): the teams stray 39 on
       average against a chance level of 32 (step 7 40 against 35).
     - Gap 3 (two seeds): the two teams' dropback shares now move apart as in real games
       (−0.32 and −0.31; real −0.31 ± 0.02; step 7 −0.35 and −0.37). Their plays (−0.54 and
       −0.54) and first downs (−0.22 and −0.23) did not come closer.
     - Gap 1 (three seeds): 121.9 rush and pass plays in regulation (step 7 122.1, real
       120.4), 21.2 drives and 7.6 punts.
     - Two new tests: `game_plans` adds what the line gives in each situation, and
       `team_pass` reads offences' and defences' habits back, beyond the line, from
       simulated games whose lines differ.
   - **What's left.** Real teams also pass more against strong offences: 0.27 points of pass
     rate per point of the opposing offence's season level (± 0.05; looking forward, 0.28
     per point of its earlier lines), but not with the game's own part of its line (0.05
     ± 0.08). Per point of the opponent's line the engine gives +0.05 (step 7 +0.03, real
     +0.18 ± 0.05). And a strong offence's drives still take fewer plays than real ones
     (step 9).
9. **Strength that sustains drives.** Done. Real strong offences keep their series on
   schedule more than they lengthen their gains; keeping the longer of two plays did the
   reverse. A second play that succeeded where the first had too now replaces it only 0.4 of
   the time, and a strong offence's drives take as many more plays as real ones'.
   - **The measure.** Per point of a team's line, on every 2021–26 play in normal times
     (153,078 plays), real against the engine (`teams`, two seeds), in points of each rate. A
     play succeeds (`models.play_success`) when the offence keeps the ball and gains 40% of
     the yards to go on first down, 60% on second or all of them on third and fourth, or gets
     a first down or a touchdown:

     | Per point of the line | Real | Step 8 | Step 9 |
     |-----------------------|-----:|-------:|-------:|
     | Plays that succeed | +0.99 ± 0.05 | +0.87 | +1.01 |
     | – on first down | +0.84 ± 0.06 | +0.77 | +0.92 |
     | – on second down | +1.07 ± 0.07 | +0.88 | +1.01 |
     | – third downs converted | +1.05 ± 0.09 | +0.92 | +1.06 |
     | – third and fourth and 10 or more converted | +0.95 ± 0.13 | +0.69 | +1.00 |
     | First downs on first down | +0.59 ± 0.05 | +0.73 | +0.66 |
     | Gains of 3 to 5 yards | −0.06 ± 0.04 | −0.16 | −0.08 |
     | Gains of 6 to 9 yards | +0.21 ± 0.03 | +0.12 | +0.18 |
     | Gains of 10 to 19 yards | +0.34 ± 0.03 | +0.44 | +0.38 |
     | Gains of 20 or more | +0.18 ± 0.02 | +0.21 | +0.19 |
     | Plays that lose yards | −0.28 ± 0.03 | −0.23 | −0.26 |

     Real strength shows the same way below the average line and above it: the success
     rate moves 1.06 and 1.00 points a point (± 0.10). The step 8 engine's moved 0.76 and
     0.88, and now 0.82 and 1.02.
   - **Why.** The engine keeps the better of two plays of the same look and ending by
     `play_value`, so a strong offence took the longer of two gains even when both kept its
     series on schedule: it made gains of 3 to 5 yards into ones of 10 to 19, and gave first
     downs on first down. Real strong offences gain 6 to 9 yards more often instead, and
     convert more second and third downs, so their drives take more plays: +0.054 ± 0.006 a
     point, the step 8 engine's +0.038.
   - **The change.** When both plays of a pair succeeded, the second replaces the first only
     `models.SWAP_SUCCESS` = 0.4 of the time (`GameModel.swap_success`; it multiplies the
     shares for plays that end differently, and with 1 the engine plays as before, play for
     play). The share was set by replaying every 2021–26 game with the league's habits (one
     seed for 1, three for the others; plays per drive, yards per play, completions and
     points per team-game as in step 7, the rest per play as above):

     | Per point of the line | Real | 1 (step 8) | 0.5 | 0.4 |
     |-----------------------|-----:|-----------:|----:|----:|
     | Plays per drive | +0.054 ± 0.006 | +0.027 | +0.048 | +0.051 |
     | Yards per play | +0.125 ± 0.006 | +0.147 | +0.130 | +0.128 |
     | Plays that succeed (points) | +0.99 ± 0.05 | +0.92 | +1.01 | +1.05 |
     | Gains of 6 to 9 yards (points) | +0.21 ± 0.03 | +0.10 | +0.20 | +0.21 |
     | Gains of 10 to 19 yards (points) | +0.34 ± 0.03 | +0.47 | +0.42 | +0.40 |
     | Completion rate (points) | +0.57 ± 0.06 | +0.61 | +0.61 | +0.65 |
     | Points | +1.02 ± 0.04 | +1.06 | +0.96 | +0.96 |
     | Points a unit of quality is worth | – | 8.3 | 7.1 | 6.8 |

     Keeping a complete pass over an incomplete one 0.26 of the time instead of 0.3 took
     completions to real (+0.54 a point) but cost points (+0.92) and giveaways (−0.032 a
     point; real −0.042), so `SWAP_COMPLETE` stays. With fewer plays replaced, a unit of
     quality is worth about 6.7 points instead of 8.3, so the per-game draws were sized again
     as in step 7: `TEAM_SD` and `GAME_SD` go from 0.155 and 0.23 to 0.19 and 0.28, which keep
     about 1.3 and 1.9 points (each team's points spread 9.08 and 8.97 around its line in two
     seeds; real 9.07). `models.run_strength` now reads a run's rank over what is left of the
     better of two's rise when a share p of the plays succeed (it divides by 1 − 0.6 p³): read
     the old way, the engine's runs came back a tenth short. Real runs' strength reads 0.030 a
     point of the line that way (0.027 the old way) and the engine's 0.028, so `RUN_QUALITY`
     stays a quarter.
   - **Results** (`teams`, two seeds; per point of a team's own line, and of its opponent's
     in brackets): the first table above, and

     | Per point of the line | Real | Step 8 | Step 9 |
     |-----------------------|-----:|-------:|-------:|
     | Plays per drive | +0.054 [+0.024] | +0.038 [+0.019] | +0.052 [+0.022] |
     | First downs per drive | +0.065 [+0.015] | +0.060 [+0.011] | +0.065 [+0.014] |
     | Yards per play | +0.125 [+0.019] | +0.138 [+0.011] | +0.130 [+0.019] |
     | Seconds per drive | +1.36 [+0.01] | +1.10 [−0.09] | +1.51 [+0.02] |
     | Drives | −0.042 [−0.051] | −0.025 [−0.041] | −0.044 [−0.059] |
     | Rush and pass plays | +0.35 [−0.01] | +0.26 [−0.04] | +0.29 [−0.11] |
     | Seconds per play (possession) | −0.04 [−0.11] | +0.00 [−0.10] | +0.00 [−0.10] |
     | Points | +1.02 [−0.06] | +1.00 [−0.01] | +0.97 [+0.02] |
     | Completion rate (points) | +0.57 [+0.06] | +0.48 [−0.04] | +0.54 [+0.02] |
     | Interceptions per 100 passes | −0.045 [+0.024] | −0.038 [+0.002] | −0.046 [−0.004] |
     | Giveaways per 100 plays | −0.042 [+0.036] | −0.027 [+0.014] | −0.036 [+0.006] |
     | Pass rate over the model (points) | +0.82 [+0.18] | +0.80 [+0.05] | +0.86 [+0.08] |

     Standard errors on the real figures as in steps 7 and 8; the engine's are about half as
     large. A strong offence's drives now take as many more plays as real ones', and its
     plays go about as much further. Its drives, completions, interceptions and giveaways
     follow the line as real ones do, or nearer. Two things moved away from real. A team's
     plays fall more with its opponent's line (−0.11 a point; step 8 −0.04, real −0.01 ±
     0.05): strong offences now hold the ball longer per drive than real ones, which also
     play a little faster (gap 3). And points follow the line a little less (+0.97 a point):
     the weakest and strongest lines call for more edge than the engine can play (gap 5).
   - Elsewhere (`check` and the box scores in the tables at the top; the habit table above):
     - `check` AUCs (three seeds): games 0.61 to 0.67 (step 8: 0.61 to 0.65), drives 0.574 to
       0.584 (0.567 to 0.577), plays 0.599 to 0.609 (0.600 to 0.606). Box scores (four map
       seeds): AUC 0.51 to 0.55 (0.52 to 0.53), and no mean moved beyond noise.
     - Habits moved within noise; the habit table's run rows are now read as `run_strength`
       reads them (real teams differ by 0.135 and 0.096 that way; 0.12 and 0.09 before).
     - Team by team, on 2025–26 replayed as `check` does (one seed): the teams stray 39 on
       average against a chance level of 32 (step 8 39 against 32).
     - Gap 3 (two seeds): plays −0.54 and −0.55 (step 8 −0.54 and −0.54; real −0.47 ± 0.02),
       first downs −0.20 and −0.22 (−0.22 and −0.23; real −0.15 ± 0.03), yards per play
       +0.07 and +0.08 (+0.09 and +0.05; real +0.06 ± 0.03), dropback shares −0.32 and −0.35
       (−0.32 and −0.31; real −0.31 ± 0.02).
     - Gap 1 (three seeds): 122.2 rush and pass plays in regulation (step 8 121.9, real
       120.4), 21.35 drives (21.2) and 7.6 punts (7.6).
     - How dropbacks end did not move, as strength keeps a play's ending: per point of the
       line, the engine's sacks −0.14 points of its dropbacks (real −0.27 ± 0.03), throws at
       or behind the line +0.11 (real −0.12 ± 0.06) and deep throws +0.01 (real +0.09 ± 0.04).
     - `models.run_strength` reads the engine's run edges back at about 0.96 of what it
       played (+0.8 reads +0.77, −0.4 reads −0.39), as before.
     - The engine is no slower: timed in turn, twice each, step 8's code took 5.1 to 5.9
       seconds for 2,000 games and step 9's 5.1 to 5.8, and fitting 31 to 33 seconds and 32.
     - Two new tests: `play_success` by down and distance; and a strong offence succeeds more
       often whether or not a second play that succeeded can replace a first, but gains more
       on the plays that succeed only when one can. The test of what the line doesn't know
       draws 0.9 instead of 0.7, to move scoring as much as before.
   - **What's left.** On long third downs the engine still converts with gains of 10 to 19
     yards where real strong offences throw deep: on third and fourth and 10 or more, per
     point of the line, gains of 10 to 19 yards +0.85 (real +0.35 ± 0.12) and of 20 or more
     +0.34 (real +0.56 ± 0.10). Its strong offences' third-down plays also gain 0 to 2 yards
     less often than real ones' (−0.38 a point; real −0.14 ± 0.08). A second play of the
     same ending cannot be a deep throw where the first was a short one: how dropbacks end
     does not follow the line (step 10). Besides that: the opponent's line in plays (gap 3)
     and the lines beyond the engine's reach (gap 5).
10. **How dropbacks end follows the line.** Done. Per point of its line, a real offence is
    sacked on 0.27 points fewer of its dropbacks (± 0.03), throws at or behind the line on
    0.12 fewer (± 0.06) and deep on 0.09 more (± 0.04); on third and fourth and 7 or more, deep
    on 0.37 more (± 0.09) and at or behind the line on 0.39 fewer (± 0.10). The engine got
    only what each team's ending habits and situations carry, since strength picks between
    two plays of the same ending. Each game's ending shifts now follow its line, with a part
    of their own on third and fourth and long.
    - **The line.** Per point of a team's line, in log-odds over a pass thrown 1 to 19 yards,
      over the mix among the real plays of the same look in each draw's window and the
      league's shift in the situation (as step 5 measured the habits), with each offence's
      habits for the season and what it adds to them on third and fourth and 7 or more
      fitted alongside (2021–26, 115,000 dropbacks; in brackets, points of each ending's
      share):

      | Per point of the line | At or behind the line | Deep (20+ yards) | Sack | Scramble |
      |-----------------------|----------------------:|-----------------:|-----:|---------:|
      | Third and fourth down, 7 or more to go | −0.023 ± 0.005 [−0.32] | +0.026 ± 0.006 [+0.33] | −0.011 ± 0.007 [−0.11] | +0.012 ± 0.008 [+0.07] |
      | Other dropbacks | −0.017 ± 0.002 [−0.24] | +0.009 ± 0.003 [+0.12] | −0.031 ± 0.003 [−0.15] | +0.005 ± 0.004 [+0.04] |

      Throws of 1 to 19 yards take up the rest: +0.23 points a point on other dropbacks,
      +0.03 on third and long. On third and fourth with 1 to 6 to go endings follow the line
      about as on early downs (sacks −0.039 against −0.027 a point); on early downs with 11
      or more to go, deep throws and sacks follow it more (+0.030 and −0.046), which the
      engine leaves with the other dropbacks. The opponent's line moves none of them much (at
      most −0.012 ± 0.006 a point). Within each offence's season the slopes are about the
      same, except that sacks follow the game's own part of the line less (−0.018 to −0.021
      on other dropbacks, where across seasons, without habits alongside, a point of the
      season's level goes with −0.059 on first and second down). Late in each half the
      line's part is weaker, most on third and long (at or behind the line +0.008 ± 0.015 a
      point, deep +0.010 ± 0.013), and outside the late windows a little stronger there
      (−0.028 and +0.031); one set of slopes is played throughout. These standard errors
      take the habits fitted alongside as known. Four of the engine's replays, measured the
      same way, moved between seeds about as they say, except throws at or behind the line,
      which moved about three times as much (sd 0.003 against ± 0.001): that column's are
      likely understated as much.
    - **Known before the game.** Measured forward as in step 8 (weeks 4–18, a team's line
      against its earlier ones), per point it had moved, on all dropbacks: at or behind the
      line −0.30 ± 0.06 points, deep +0.19 ± 0.04, sacks −0.14 ± 0.04 and scrambles +0.04: as
      much as the table gives (−0.25, +0.15, −0.14 and +0.05) or a little more.
    - **Habits beyond the line.** Without the line's part, real teams' lasting ending habits
      spread 0.20, 0.18, 0.20 and 0.56 in log-odds (at or behind the line, deep, sack and
      scramble; with it 0.21, 0.18, 0.24 and 0.56), and half a season predicts the other half
      with reliabilities of 0.54, 0.39, 0.29 and 0.70: `models.ENDING_SD` goes from 0.21,
      0.18, 0.24 and 0.56 to 0.20, 0.18, 0.20 and 0.56. On third and fourth with 7 or more
      to go, teams throw at or behind the line and deep more or less often than their
      habits elsewhere, by a lasting 0.28 each (± 0.04 and 0.07; reliabilities 0.25 and
      0.20); their sacks and scrambles there follow their habits elsewhere
      (`models.LONG_ENDING_SD`), and on third and fourth with 1 to 6 to go all four do.
      Defences differ too, beyond the offences they face: by 0.10, 0.10, 0.11 and 0.10
      (reliabilities 0.26, 0.14, 0.15 and 0.08, the last within noise of none). The engine
      does not play those yet.
    - **The change.** `teams.game_plans` adds the line's part to each offence's ending habits:
      `teams.ENDING_LINE` (the table above) times the points its line expects of it over
      22.4, the other dropbacks' row to all its dropbacks, and what third and fourth with 7
      or more adds to it to four new habits for those downs (`models.LONG_ENDING_HABITS`,
      such as `deep_long`, which the engine adds to the others there:
      `models.long_dropback`). `teams.team_endings` fits each team's habits and what it adds
      to them there together, beyond what each game's line gives them; measured without
      lines, they keep it and are replayed with `ending_line=0`. The QualityMap prices the
      line's part as it prices the habits, its random habits spread by as much more as real
      lines give (3.8 points a team-game). With endings that follow the line, interceptions
      followed it less: per point of the line, −0.023 per 100 passes (step 9 −0.046, real
      −0.045 ± 0.016). Strong offences now throw deep more often, where passes are
      intercepted most, and within each kind of throw the engine's interceptions follow the
      line less than real ones (deep −0.06 a point, real −0.19; 1 to 19 yards −0.04 and
      −0.05; at or behind the line −0.00 and −0.02). So the share of the time a second play
      replaces a first when one of them is a turnover (`models.SWAP_TURNOVER`) was sized
      again by replaying every 2021–26 game with the league's habits (three seeds each):

      | Per point of the line | Real | 0.15 | 0.2 |
      |-----------------------|-----:|-----:|----:|
      | Interceptions per 100 passes | −0.045 ± 0.016 | −0.028 | −0.050 |
      | Fumbles lost per 100 plays | −0.017 ± 0.006 | −0.011 | −0.016 |
      | Giveaways per 100 plays | −0.042 ± 0.009 | −0.029 | −0.044 |
      | Completion rate (points) | +0.57 ± 0.06 | +0.53 | +0.50 |
      | Points | +1.02 ± 0.04 | +0.98 | +0.96 |
      | Points a unit of quality is worth | – | 6.7 | 6.7 |

      It goes from 0.15 to 0.2. Interceptions and lost fumbles keep their levels (2.25 per
      100 passes and 0.73 per 100 plays; 2.27 and 0.70 with 0.15), and a unit of quality is
      worth as much as before, so `TEAM_SD` and `GAME_SD` stay.
    - **Results** (`teams`, two seeds). How dropbacks end, per point of a team's line, in
      points of each share (measured simply, without habits; the line's own part comes back
      in the second table):

      | Per point of the line | Real | Step 9 | Step 10 |
      |-----------------------|-----:|-------:|--------:|
      | Throws of 1 to 19 yards | +0.33 ± 0.07 | +0.06 | +0.21 |
      | Throws at or behind the line | −0.12 ± 0.06 | +0.11 | −0.04 |
      | Deep throws | +0.09 ± 0.04 | +0.01 | +0.09 |
      | Sacks | −0.27 ± 0.03 | −0.14 | −0.25 |
      | Scrambles | −0.02 ± 0.04 | −0.03 | −0.01 |
      | Completions (of throws) | +0.57 ± 0.05 | +0.52 | +0.48 |
      | Third and fourth, 7 or more: at or behind the line | −0.39 ± 0.10 | −0.04 | −0.29 |
      | – deep throws | +0.37 ± 0.09 | +0.02 | +0.24 |
      | – sacks | −0.18 ± 0.08 | −0.12 | −0.26 |
      | – completions (of throws) | +0.21 ± 0.14 | +0.51 | +0.44 |

      The line's own part, measured on the engine's replays as on real games (the first
      table): on third and fourth and 7 or more, at or behind the line −0.025 a point, deep
      +0.025, sacks −0.013 and scrambles +0.019; on other dropbacks −0.012, +0.009, −0.035 and
      +0.004. Each is within about two standard errors of what the engine plays, and of
      real, except throws at or behind the line on other dropbacks: they read −0.012 where it
      plays −0.017, and over four replays (these two, and two before the turnovers' share
      changed) −0.009 to −0.019. And per point of each side's line, as in step 9 (opponent's
      in brackets):

      | Per point of the line | Real | Step 9 | Step 10 |
      |-----------------------|-----:|-------:|--------:|
      | Points | +1.02 [−0.06] | +0.97 [+0.02] | +0.95 [−0.08] |
      | Completion rate (points) | +0.57 [+0.06] | +0.54 [+0.02] | +0.51 [+0.02] |
      | Interceptions per 100 passes | −0.045 [+0.024] | −0.046 [−0.004] | −0.039 [+0.001] |
      | Fumbles lost per 100 plays | −0.017 [+0.008] | −0.009 [−0.000] | −0.021 [+0.002] |
      | Giveaways per 100 plays | −0.042 [+0.036] | −0.036 [+0.006] | −0.043 [+0.018] |
      | Yards per play | +0.125 [+0.019] | +0.130 [+0.019] | +0.129 [+0.013] |
      | Plays per drive | +0.054 [+0.024] | +0.052 [+0.022] | +0.056 [+0.019] |
      | Seconds per drive | +1.36 [+0.01] | +1.51 [+0.02] | +1.62 [−0.07] |
      | Rush and pass plays | +0.35 [−0.01] | +0.29 [−0.11] | +0.35 [−0.13] |
      | Dropback share (points) | +0.26 [+0.46] | +0.33 [+0.33] | +0.28 [+0.34] |
      | Pass rate over the model (points) | +0.82 [+0.18] | +0.86 [+0.08] | +0.80 [+0.08] |

      Standard errors on the real figures as in steps 7 to 9; the engine's are about half as
      large. A strong offence's dropbacks now end more as real ones' do: sacked less, deep
      more, at or behind the line less, most of all on third and long. Its giveaways follow
      the line as real ones do (lost fumbles a little more), and its interceptions nearly
      so. Its plays rose with the line as real ones' do (+0.35 a point), but its drives take
      longer still (+1.62 seconds a point) and its opponents run fewer plays (gap 3). Points
      follow the line a little less (+0.95; ± 0.025), within noise of step 9.
    - Elsewhere (`check` and the box scores in the tables at the top; the habit table above):
      - `check` AUCs (five seeds): games 0.61 to 0.68 (step 9, three seeds: 0.61 to 0.67),
        drives 0.571 to 0.582 (0.574 to 0.584), plays 0.598 to 0.609 (0.599 to 0.609). What
        gives the games away is what did before: timeouts in the last two minutes, penalties
        and the seconds between snaps. Three seeds before the turnovers' share changed gave
        games 0.61 to 0.63. Box scores (four map seeds): AUC 0.50 to 0.53 (0.51 to 0.55), and
        no mean moved beyond noise.
      - Habits: throws at or behind the line are reproduced 0.70 (step 9 0.63), sacks 0.51
        (0.49), deep throws 0.46 (0.47) and scrambles 0.79 (0.78). On third and fourth with 7
        or more, at or behind the line 0.48 (step 9 0.20) and deep 0.46 (0.41), each ± 0.12
        to 0.3. The rest moved within noise.
      - Team by team, on 2025–26 replayed as `check` does (one seed): the teams stray 39 on
        average against a chance level of 30 (step 9 39 against 32).
      - Gap 3 (two seeds): plays −0.56 and −0.53 (step 9 −0.54 and −0.55; real −0.47 ±
        0.02), first downs −0.27 and −0.23 (−0.20 and −0.22; real −0.15 ± 0.03; −0.21 and
        −0.20 before the turnovers' share changed), yards per play +0.06 and +0.02 (+0.07 and
        +0.08; real +0.06 ± 0.03), dropback shares −0.34 and −0.33 (−0.32 and −0.35; real
        −0.31 ± 0.02).
      - Gap 1 (five seeds): 122.1 rush and pass plays in regulation (step 9 122.2, real
        120.4), 21.4 drives (21.35) and 7.7 punts (7.6).
      - Gap 5: teams whose lines implied 16 points or fewer scored 1.0 over them (step 9
        1.6), and those above 31 scored 0.7 over (step 9 2.1 under; ± 1.0).
      - On third and fourth and 10 or more, per point of the line, gains of 10 to 19 yards
        +0.73 (step 9 +0.85, real +0.35 ± 0.12) and of 20 or more +0.40 (+0.34, real +0.56 ±
        0.10); third-down plays gaining 0 to 2 yards −0.27 (−0.38, real −0.14 ± 0.08).
      - The engine is no slower: timed in turn, twice each, step 9's code took 5.0 to 5.5
        seconds for 2,000 games and step 10's 5.2 to 5.7, and fitting 32 to 33 seconds and 29
        to 33.
      - Tests: `game_plans` adds the line's part to the ending habits (and none with
        `ending_line=0`); `team_endings` reads offences' sack and third-and-long habits back
        net of the line from simulated games whose lines differ; and the third-and-long
        habits come back apart from the rest.
    - **What's left.** Throws at or behind the line on other dropbacks follow the line less
      in the engine's replays than the engine plays it (above), and so less than real ones
      (−0.04 points a point on all dropbacks; real −0.12 ± 0.06). Within each kind of throw
      its interceptions follow the line less than real ones; a larger turnovers' share makes
      up for it on the whole. On third and long its completions follow the line more (+0.44
      points a point; real +0.21 ± 0.14), and its strong offences convert with gains of 10 to
      19 yards more than real ones. Endings follow the line less late in each half in real
      games, and defences' own ending habits are not played (phase 3: pass rush and
      coverage). Besides those: the opponent's line in plays (gap 3; steps 11 and 12).
11. **Pace follows the line.** Done. Within each team's season, per point of its line, a
    real offence snaps 0.055 seconds sooner after a play that leaves the clock running (±
    0.018) and goes without a huddle on 0.3 points more of its snaps (± 0.07). The engine's
    strong offences, ahead more often, let the clock run (0.047 seconds later a point) and
    hurried a little less. Most of the real part is no-huddle use, which follows the line
    beyond each team's habit, and home field, which the line carries too: at home real
    offences go without a huddle more often and snap sooner. Each game's no-huddle use now
    follows its line and home field, and its pace home field.
    - **The line and home field.** Going to the line without a huddle, on first to third
      down outside the end of each half (2021–26, 153,000 snaps), in log-odds over the
      engine's model of the offence's choice, with each offence's habits for the season
      fitted alongside as step 1 measured them (in brackets, points of the share):

      | Going without a huddle | Per point of its line | At home | Per point of the opponent's line |
      |------------------------|----------------------:|--------:|---------------------------------:|
      | Within 8 points or ahead | +0.037 ± 0.009 [+0.20] | +0.17 ± 0.04 [+0.93] | +0.006 ± 0.007 |
      | Down 9 or more | +0.076 ± 0.011 [+0.70] | +0.18 ± 0.06 [+1.7] | −0.001 ± 0.010 |

      (The last column comes from fits with all three; the other two move by at most 0.006
      with it.) Without home field, the line's part when not trailing reads +0.047 ± 0.008, as
      home teams' lines are higher. It holds in each score group from up 9 or more (+0.024)
      to tied (+0.064), in both halves, on each down and in 2021–23 and 2024–26 (+0.049 and
      +0.042). Fitted without habits it reads only +0.019 a point: across teams, high lines
      go with little more no-huddle use by habit, and the part within each team's games is
      the larger.

      Seconds from the end of a play to the next snap, over the league that season in the
      same score group and tempo, with each offence's paces for the season fitted
      alongside: after a play that leaves the clock running, the line's part is −0.008 ±
      0.010 a point (one slope for huddled and no-huddle snaps alike) and home field's −0.39
      ± 0.05;
      huddled −0.39 ± 0.05, without a huddle −0.40 ± 0.18, and after the clock restarts
      (out of bounds) −0.24 ± 0.12. By score group home field reads −0.32 (up 9 or more) to
      −0.60 (down 9 or more), by season −0.09 (2023) to −0.61 (2025), each ± 0.08 to 0.18.
      Without home field, the line's part on huddled snaps reads −0.019 ± 0.011: within each
      team's season, a real offence's pace follows home field, not its line. The opponent's
      line adds +0.014 ± 0.008 seconds a point. 35 of the 1,552 games were played at neutral
      sites; the games table does not say which, so the fits and the engine take the listed
      home team, and leaving those games out moves no figure by more than 0.006.
    - **Known before the game.** Measured forward as in steps 8 and 10 (weeks 4–18, a team's
      line against its earlier ones), per point it had moved: no-huddle use +0.22 ± 0.07
      points of the share, and +1.2 ± 0.3 at home; huddled pace −0.004 ± 0.015 seconds a
      point, and −0.39 ± 0.07 at home. As much as the fits give, or a little more.
    - **Habits beyond the line.** Net of the line and home field, real teams' lasting
      no-huddle habits spread as before (1.04 in log-odds across half-seasons, ± 0.07; 1.04
      without them), and when trailing by 9 or more each team's habit is still about 0.70 of
      its usual one plus a part of its own (sd 0.44 ± 0.09; 0.34 ± 0.12 without them). So
      `HURRY_SD`, `BEHIND_SLOPE` and `BEHIND_SD` stay at 1.15, 0.74 and 0.5. A wider prior
      for the part of its own would raise the engine's no-huddle use when trailing (below),
      but out of sample it predicts the other half of each season worse: on snaps down 9 or
      more, log loss 0.2898 at an sd of 0.5, 0.2907 at 0.6 and 0.2917 at 0.7 (0.2889 at
      0.4, which would lower the level further). Each team plays about half its games at
      home, so home field changes little in how its paces spread.
    - **The change.** `teams.game_plans` adds the line's part to each offence's no-huddle
      habits: `teams.HURRY_LINE` (0.037 in log-odds a point, 0.076 when down 9 or more) times
      the points its line expects of it over 22.4. It adds home field's too: `HURRY_HOME`
      (0.18) to both no-huddle habits and `PACE_HOME` (−0.39 seconds) to both paces, half to
      the home offence and half taken off the away one, wherever the engine plays them
      (after a play that leaves the clock running outside the late windows, and after one
      that restarts it). `teams.team_tempo` fits each team's tempo habits beyond these, given
      the games' lines; measured without lines, they keep them and are replayed with
      `tempo_line=0`. The QualityMap prices them as it prices the habits. They are small
      against the spread of its random tempo habits (1.4 in log-odds and 1.2 seconds), so it
      was not widened, and a unit of quality is worth as much as before (6.7 to 6.8 points
      over the four map seeds).
    - **Results** (`teams`, four seeds; step 10 two). Per point of each side's line, as in
      steps 7 to 10 (opponent's in brackets):

      | Per point of the line | Real | Step 10 | Step 11 |
      |-----------------------|-----:|--------:|--------:|
      | Seconds per drive | +1.36 [+0.01] | +1.62 [−0.07] | +1.39 [+0.06] |
      | Seconds per play, normal times | −0.041 [−0.093] | −0.006 [−0.092] | −0.040 [−0.079] |
      | – after a play that leaves the clock running | −0.028 [−0.054] | +0.018 [−0.069] | −0.015 [−0.053] |
      | – after a play that stops it | +0.027 [−0.066] | +0.075 [−0.038] | +0.069 [−0.020] |
      | No-huddle share (points) | +0.11 [+0.23] | −0.06 [+0.22] | +0.11 [+0.18] |
      | Rush and pass plays | +0.35 [−0.01] | +0.35 [−0.13] | +0.32 [−0.10] |
      | Plays in normal times | +0.31 [−0.04] | +0.32 [−0.13] | +0.32 [−0.09] |
      | Plays per drive | +0.054 [+0.024] | +0.056 [+0.019] | +0.054 [+0.021] |
      | Drives | −0.042 [−0.051] | −0.042 [−0.058] | −0.042 [−0.055] |
      | Pass rate over the model (points) | +0.82 [+0.18] | +0.80 [+0.08] | +0.84 [+0.08] |
      | Points | +1.02 [−0.06] | +0.95 [−0.08] | +1.00 [−0.01] |

      Standard errors on the real figures as in steps 7 to 10 (seconds per drive ± 0.20,
      seconds per play ± 0.014 to 0.024, the no-huddle share ± 0.1 points, plays ± 0.04 to 0.05,
      points ± 0.05); the engine's are about half as large. Within each offence's season
      (the engine's: each replay's half-season, as its habits), per point of each side's
      line, and at home with home field fitted alongside:

      | Within each team's season | Real | Step 10 | Step 11 |
      |---------------------------|-----:|--------:|--------:|
      | Seconds after a play that leaves the clock running | −0.057 [−0.028] | +0.046 [−0.050] | −0.020 [−0.035] |
      | – at home | −0.46 ± 0.07 | +0.00 | −0.45 |
      | Seconds per play, normal times | −0.050 [−0.078] | +0.023 [−0.072] | −0.029 [−0.064] |
      | – at home | −0.25 ± 0.09 | +0.05 | −0.36 |
      | No-huddle share (points) | +0.33 [+0.16] | −0.11 [+0.15] | +0.24 [+0.12] |
      | – at home | +0.91 ± 0.24 | −0.16 | +0.94 |
      | Seconds per drive | +1.04 [−0.06] | +1.57 [+0.01] | +1.45 [+0.09] |
      | – at home | +0.4 ± 1.3 | +0.0 | −1.7 |
      | Rush and pass plays | +0.31 [−0.02] | +0.29 [−0.15] | +0.29 [−0.12] |

      And the seconds after a play that leaves the clock running, split as in the
      measurement above (per point of the line within each team's season; the engine's two
      seeds each):

      | Per point of the line | Real | Step 10 | Step 11 |
      |-----------------------|-----:|--------:|--------:|
      | Seconds after the play | −0.055 ± 0.018 | +0.047, +0.040 | −0.024, −0.019 |
      | – the play's own length | +0.005 | +0.004, +0.005 | +0.005, +0.005 |
      | – the league's in its window and score group | +0.010 | +0.021, +0.020 | +0.018, +0.016 |
      | – what going without a huddle takes off | −0.041 ± 0.009 | +0.017, +0.013 | −0.027, −0.032 |
      | – the rest (mostly home field, which goes with the line) | −0.029 ± 0.013 | +0.005, +0.002 | −0.021, −0.008 |

      A strong offence now goes without a huddle more often in its games, as real ones do
      (+0.11 points a point), and snaps sooner; and so does each offence at home. Its drives
      take as much longer as real ones' (+1.39 seconds a point; step 10 +1.62, real +1.36),
      and points follow the line a little more (+1.00 a point; step 10 +0.95, real +1.02).
      Its opponents run 0.10 fewer plays a point (step 10 0.13, real 0.01). Within each
      season the engine's strong offences still let more of the clock run than real ones:
      the scores and windows they play in let more of it run (+0.017 seconds a point against
      +0.010), and going without a huddle takes off 0.7 of what it does in real games.
    - Elsewhere (`check` and the box scores in the tables at the top; the habit table above):
      - `check` AUCs (five seeds): games 0.61 to 0.64 (step 10 0.61 to 0.68; with the same
        seeds 0.026 lower on average, ± 0.013), drives 0.574 to 0.581 (0.571 to 0.582),
        plays 0.600 to 0.607 (0.598 to 0.609). The seconds between snaps give games away
        less often (among the eight features that help most in two seeds of five; step 10
        four), as games' paces spread a little more (sd 1.35 seconds a play in normal times;
        step 10 1.30, real 1.56). Box scores (four map seeds): AUC 0.51 to 0.54 (0.50 to
        0.53), and no mean moved beyond noise.
      - No-huddle use outside the end of each half (`check`, five seeds): ahead 5.4% of
        snaps (step 10 5.3%, real 5.0%), tied 6.3% (5.9%, 5.6%), down 1 to 8 6.9% (6.9%,
        7.1%), down 9 or more 12.4% (12.9%, 13.9%).
      - Habits: no-huddle use is reproduced 0.90 (step 10 0.92), down 9 or more 0.84 (0.88),
        and the paces 0.84 and 0.68 (0.83 and 0.67), now fitted and played beyond the line
        and home field. The rest moved within noise.
      - Team by team, on 2025–26 replayed as `check` does (one seed): the teams stray 38 on
        average against a chance level of 33 (step 10 39 against 30).
      - Gap 3 (four seeds): plays −0.53 to −0.55 (step 10 −0.56 and −0.53; real −0.47 ±
        0.02), no-huddle use −0.07 to −0.10 (−0.12 and −0.11; real −0.03 ± 0.03), first
        downs −0.19 to −0.23 (−0.27 and −0.23; real −0.15 ± 0.03), yards per play +0.04 to
        +0.07 (+0.06 and +0.02; real +0.06 ± 0.03), dropback shares −0.31 to −0.34 (−0.34
        and −0.33; real −0.31 ± 0.02).
      - Gaps 1 and 2 (five seeds): 121.9 rush and pass plays in regulation (step 10 122.1,
        real 120.4), 21.35 drives (21.4) and 7.6 punts (7.7). The end of each half did not
        move beyond noise (gap 2).
      - The engine is no slower. On a machine slower than step 10's, timed in turn four
        times each, step 10's code took 7.1 to 8.8 seconds for 2,000 games and step 11's
        7.5 to 9.1 (in the last two rounds both 7.5 to 8.5), and fitting 42 to 45 seconds
        and 43 to 44.
      - Tests: `game_plans` adds the line's and home field's parts to the tempo habits (and
        none with `tempo_line=0`); `team_tempo` reads offences' no-huddle habits back net of
        the line, and their paces net of home field, from simulated games whose lines differ;
        measured without lines, a no-huddle habit keeps the line's part, and a team's pace on
        its home games home field's.
    - **What's left.** When trailing by 9 or more the engine's offences now go without a
      huddle less often: on 13.4% to 13.8% of their snaps over all 2021–26 games (`teams`,
      four seeds; step 10 14.1% and 14.4%, real 15.3%). Their trailing no-huddle use now
      rises with the line as real teams' does, but the weakest teams' is too low (lines under
      19 points, one seed: 11.6%; step 10 14.1%, real 13.4%). A trailing habit measured with
      the line in it had taken in only about 80% of the line's part, being shrunk toward the
      league's, while the engine now plays all of it: weak teams, which trail most often,
      come out lower than before, and strong ones higher. Out of sample, habits and line
      together predict real snaps better than the habits did alone (log loss 0.2898 against
      0.2939), but at a level 0.3 points lower (15.0% against 15.3%, real 15.8%); in the
      engine's replays the level fell by 0.6. Within each season the engine's strong
      offences still let more of the clock run than real ones (above). Real offences snap
      sooner after a play that stops the clock against a strong opponent (−0.066 seconds a
      point of its line, ± 0.024; the engine's −0.020), and their opponents' plays barely
      follow their lines (gap 3). At home, real offences also leave the clock running after
      more of their plays (+0.6 points of them, ± 0.3) and run more plays a drive (+0.06 ±
      0.04), which the engine does not play: its home offences snap 0.11 seconds a play
      sooner than real ones in normal times, and their drives take 1.7 seconds less (real
      0.4 more, ± 1.3). And real home offences score 0.7 points more than their lines expect
      (± 0.3, within each team's season; the engine's 0.2), which may be chance.
12. **Each game's tempo.** Done. Planned as "the opponent's line": real teams' plays barely
    follow their opponents' lines (−0.01 a point, ± 0.05), where the engine's ran 0.10 fewer
    a point, and the two teams' plays in a game move apart more in the engine's games than in
    real ones (gap 3). But beyond each offence's own line and habits the opponent's line adds
    little to its plan or its tempo (its pass rate +0.004 ± 0.003 in log-odds a point, step 8;
    its no-huddle use +0.006 ± 0.007 and its pace +0.014 ± 0.008 seconds, step 11), the two
    slopes on plays differ by 0.08 ± 0.05, and gap 3 is as wide beyond both lines. Gap 3
    comes from each game's total, which spread too little: in real games each offence's tempo
    swings from game to game beyond its habits, and the engine played none of that. Each game
    now draws its tempo.
    - **Where gap 3 comes from.** With S the two teams' rush and pass plays together (the
      game's total) and D the one's less the other's, the two teams' plays correlate as
      (Var S − Var D) / (Var S + Var D). Over all 2021–26 games (the engine's `teams`
      replays, four seeds each):

      | Rush and pass plays in each game | Real | Step 11 | Step 12 |
      |----------------------------------|-----:|--------:|--------:|
      | Each team's (sd) | 8.2 and 8.5 | 8.2 and 8.4 | 8.3 and 8.4 |
      | The two together, S (sd) | 8.49 ± 0.20 | 7.64 | 7.82 |
      | One less the other, D (sd) | 14.43 ± 0.3 | 14.68 | 14.79 |
      | The two teams' correlation | −0.49 ± 0.02 | −0.57 | −0.56 |
      | – beyond both lines | −0.50 | −0.57 | −0.56 |

      (Gap 3's `tendencies.pair_stats` reads −0.47 real and −0.53 at both steps on the same
      replays.) Each team's plays spread as in real games, and D within noise, but S too
      little. Its variance beyond the game's total and spread lines and each season's level,
      split by when the plays come (step 11 two seeds):

      | Variance of the game's plays | Real | Step 11 | Step 12 |
      |------------------------------|-----:|--------:|--------:|
      | All (sd) | 69.6 ± 3.3 (8.34) | 59.5 (7.71) | 63.1 (7.94) |
      | – normal times | 31.0 | 27.2 | 31.0 |
      | – the late windows of each half | 22.7 | 20.4 | 21.0 |
      | – overtime | 12.7 | 10.6 | 11.0 |
      | – twice the late windows' covariance with overtime | 6.5 | 3.8 | 4.3 |
      | – twice normal times' with the late windows | −1.7 | −1.7 | −3.4 |
      | – twice normal times' with overtime | −1.6 | −0.8 | −0.8 |
      | Games that go to overtime | 6.2% | 4.4% | 4.5% |

      The plays in normal times are N = (T − other) / m: T the clock that runs in them, other
      the part of it spent on kicks, penalties and the rest, and m the mean seconds from a
      rush or pass to the next snap. Most of their spread comes from m (beyond the lines, 32.7
      of real games' 31.0, with −5.4 back through its covariance with `other`), and at step
      11 m spread less (2.52 s² against 2.87): above all the seconds after plays that leave
      the clock running, whose mean over each game (both offences) spread 1.2 s² against 2.2.
    - **Each game's tempo.** Each offence's tempo in each game (2021–26, 3,103 team-games),
      beyond chance, beyond its habits for the half-season (even or odd weeks, as `teams`
      measures them) and beyond its line's and home field's parts (step 11):
      - Its no-huddle use outside the late windows, within 8 points or ahead, in log-odds over
        the engine's model, moves from game to game with a variance of 0.51 beyond chance (sd
        about 0.74, as the estimate reads −0.04 on games without swings). Down 9 or more its
        variance is 0.35 (the estimate reads −0.16 without swings), and it goes with the
        swing when not trailing (covariance 0.38): down 9 or more each game's swing is about
        0.7 of the other plus a part of its own, as the habits are.
      - Its seconds before a huddled snap after a play that leaves the clock running (over
        the league that season in the same score group, less home field's part) move with a
        variance of 0.72 s² beyond chance (sd 0.85 seconds), of which the two offences in a
        game share 0.13 (sd 0.36). Their no-huddle swings the two barely share (0.035).
      - The two go together (covariance −0.17, correlation about −0.27): on a day an offence
        goes without a huddle more often, it huddles faster too.
      - Part of each swing carries to the team's next game in the half-season (covariance
        +0.10 in log-odds² and +0.25 s², against games shuffled within the half): about a fifth
        of the no-huddle swing and a third of the pace's. A team's last game says a little
        about its next.
      - Its seconds before no-huddle snaps swing too (3.7 s² beyond chance), but chance makes
        most of their spread, and more of it in the engine's replays than in real games (15
        s² against 9.3), so the estimate could not be checked on them; they were left out.

      The engine's step 11 replays, measured the same way, show none of it: −0.04 to +0.01
      on each figure, and −0.16 down 9 or more.
    - **The change.** `engine.simulate` draws, for each offence in each game, a swing of its
      no-huddle habit outside the late windows (sd 0.81 in log-odds; down 9 or more 0.88 of
      it plus one of its own, sd 0.55) and one of its seconds before huddled snaps wherever
      the engine plays its pace (sd 0.78 seconds, correlated −0.33 with its no-huddle
      swing), plus one of 0.40 seconds that both offences share. The sizes are
      `models.HURRY_GAME_SD` and the rest, in six new `GameModel` fields (0 in models
      pickled before step 12, which play as before). A swing in log-odds raises a small
      chance on average (σ is convex below one half), so each no-huddle swing is centred
      where it is played: `models.logit_centre` takes off the shift c that keeps the chance
      over games at the habit's, E[σ(L − c + sd z)] = σ(L) (uncentred, a swing of 0.8 would
      raise a 7% share by about 1.4 points). Over 3,000 league games the no-huddle shares
      stayed the habits' (within 8 points or ahead 7.08% of free snaps without the swings
      and 7.11% with them; down 9 or more 15.19% and 15.18%). Measured the same way as real
      games, the replays read less than the sizes they play, so the sizes were raised until
      the replays read as real games do (`teams`, all 2021–26 games):

      | Per team-game, beyond chance and habits | Real | Step 11 (no swings) | First sizes (two seeds) | As played (four seeds) |
      |-----------------------------------------|-----:|--------------------:|------------------------:|-----------------------:|
      | No-huddle use, within 8 or ahead (log-odds²) | 0.51 | −0.04 | 0.45, 0.39 | 0.48 to 0.57 (0.51) |
      | – down 9 or more | 0.35 | −0.16 | 0.12, 0.17 | 0.27 to 0.38 (0.33) |
      | – covariance of the two | 0.38 | −0.01 | 0.22, 0.26 | 0.30 to 0.35 (0.32) |
      | Seconds before huddled snaps (s²) | 0.72 | 0.00 | 0.65, 0.70 | 0.67 to 0.75 (0.71) |
      | – shared by both offences | 0.13 | 0.01 | 0.13, 0.04 | 0.07 to 0.20 (0.13) |
      | No-huddle use with pace | −0.17 | 0.00 | −0.14, −0.14 | −0.15 to −0.17 (−0.16) |

      The first sizes were the measured ones (0.74, 0.70 and 0.47 in log-odds; 0.77 and 0.36
      seconds; −0.30); as played they are 0.81, 0.88 and 0.55; 0.78 and 0.40; −0.33. The real
      figures come from half as many team-games as each seed's, so they carry about 1.4 times
      the spread of the seeds. A unit of quality is worth as much as before (6.6 to 6.8 points
      over the four map seeds; step 11 6.7 to 6.8).
    - **Results** (`teams`, four seeds each; the tables above). The game's total spreads more
      (variance 63.1 beyond the lines; step 11 59.5, real 69.6 ± 3.3), the rise all in normal
      times, which now spread as in real games (31.0), as m does (2.83 s²; step 11 2.52, real
      2.87). In league play between equal teams (12,000 games) the swings raised normal times'
      Var S by 2.8 (23.1 to 25.9) but the whole game's by only 0.4 (58.2 to 58.6, ± 1.1),
      against 3.6 ± 1.4 in the replays; Var D moved within noise there too (200.8 to 203.3,
      ± 3.7). Gap 3: the two teams' plays now correlate −0.51 to −0.54 (step 11 −0.53 to
      −0.55, real −0.47 ± 0.02), as S rose a little (sd 7.82; step 11 7.64, real 8.49) and D
      stayed (14.79; 14.68, real 14.43). Their seconds per play now go together a little, as
      in real games (−0.02 to +0.06; step 11 −0.03 to 0.00, real +0.03 ± 0.04), and their
      no-huddle use apart less (−0.05 to −0.08; −0.07 to −0.10, real −0.03 ± 0.03). Each
      offence's tempo still follows the lines as at step 11 (per point of each side's line,
      opponent's in brackets):

      | Per point of the line | Real | Step 11 | Step 12 |
      |-----------------------|-----:|--------:|--------:|
      | Rush and pass plays | +0.35 [−0.01] | +0.32 [−0.10] | +0.31 [−0.09] |
      | – in normal times | +0.31 [−0.04] | +0.32 [−0.09] | +0.30 [−0.08] |
      | Drives | −0.042 [−0.051] | −0.042 [−0.055] | −0.035 [−0.051] |
      | Plays per drive | +0.054 [+0.024] | +0.054 [+0.021] | +0.049 [+0.020] |
      | Seconds per drive | +1.36 [+0.01] | +1.39 [+0.06] | +1.23 [+0.05] |
      | Seconds per play, normal times | −0.041 [−0.093] | −0.040 [−0.079] | −0.045 [−0.071] |
      | – after a play that leaves the clock running | −0.028 [−0.054] | −0.015 [−0.053] | −0.014 [−0.048] |
      | – after a play that stops it | +0.027 [−0.066] | +0.069 [−0.020] | +0.057 [−0.018] |
      | No-huddle share (points) | +0.11 [+0.23] | +0.11 [+0.18] | +0.12 [+0.15] |
      | Pass rate over the model (points) | +0.82 [+0.18] | +0.84 [+0.08] | +0.84 [+0.08] |
      | Points | +1.02 [−0.06] | +1.00 [−0.01] | +0.96 [−0.01] |

      Standard errors as in step 11. No pooled slope moved by more than 1.5 standard errors.
      Within each team's season (as in step 11's table) the largest moves were in the seconds
      after a play that stops the clock (+0.058 a point; step 11 +0.084, real +0.039) and the
      seconds per drive (+1.20; step 11 +1.45, real +1.04), both toward real games; the plays
      read +0.27 [−0.10] (+0.29 [−0.12], real +0.31 [−0.02]).
    - Elsewhere (`check` and the box scores in the tables at the top; the habit table above):
      - `check` AUCs (five seeds): games 0.59 to 0.68 (step 11 0.61 to 0.64; with the same
        seeds +0.008 on average, ± 0.018), drives 0.569 to 0.577 (0.574 to 0.581), plays 0.599
        to 0.610 (0.600 to 0.607). Games' paces now spread as in real games (sd 1.50 to 1.59
        seconds a play in normal times; step 11 1.32 to 1.39, real 1.56), and the seconds
        between snaps are no longer among the eight features that give games away most (step
        11 two seeds of five). Box scores (four map seeds): AUC 0.51 to 0.54 (0.51 to 0.54;
        over eight subsamples of each run 0.525 against 0.522), and no mean moved beyond noise.
      - No-huddle use outside the end of each half (`check`, five seeds): ahead 5.5% of snaps
        (step 11 5.4%, real 5.0%), tied 6.1% (6.3%, 5.6%), down 1 to 8 6.8% (6.9%, 7.1%), down
        9 or more 12.6% (12.4%, 13.9%). Over all 2021–26 games (`teams`, four seeds) the
        engine's offences go without a huddle on 8.4% of snaps (step 11 8.2%, real 8.7%), and
        down 9 or more on 14.1% (13.6%, real 15.3%).
      - Habits (four seeds): no-huddle use is reproduced 0.93 (step 11 0.90), down 9 or more
        0.91 (0.84), and the paces 0.83 and 0.68 (0.84 and 0.68). The rest moved within noise
        (one seed moves the share of third downs converted by up to 0.4).
      - Team by team, on 2025–26 replayed as `check` does (one seed): the teams stray 40 on
        average against a chance level of 27 (step 11 38 against 33; the chance level has read
        27 to 33 over the last three steps).
      - Gap 3 (four seeds): plays −0.51 to −0.54 and no-huddle use −0.05 to −0.08 (above),
        first downs −0.21 to −0.23 (step 11 −0.19 to −0.23; real −0.15 ± 0.03), yards per
        play +0.04 to +0.09 (+0.04 to +0.07; real +0.06 ± 0.03), dropback shares −0.30 to
        −0.33 (−0.31 to −0.34; real −0.31 ± 0.02).
      - Gaps 1 and 2 (five seeds): 122.2 rush and pass plays in regulation (step 11 121.9,
        real 120.4), 21.45 drives (21.35) and 7.7 punts (7.6); over all 2021–26 games (four
        seeds each) 122.7 against step 11's 122.5 (real 122.3). The end of each half did not
        move beyond noise (gap 2).
      - The engine is no slower: on a faster machine, timed in turn twice each, step 11's code
        took 6.4 to 7.1 seconds for 2,000 games and step 12's 6.5 to 7.7 (on average 6.8 and
        6.9), and fitting 31 to 32 seconds and 32 to 33.
      - Tests: `models.logit_centre` keeps a chance at its level over normal swings of its
        log-odds (sd 0.5 to 1.5, chances from 0.25% to 99.3%), lowers small chances' log-odds
        and raises large ones', and does nothing without a swing; fitted models carry the
        step's sizes, and with larger ones each offence's no-huddle share spreads more from
        game to game at the same level, and the two offences' paces go together more. The
        check that a team's own form spreads its points now plays 4,000 games instead of
        1,500: once the swings moved the random draws, its seed drew a gap of 0.69 against
        its bar of 0.8. Over ten seeds and 1,500 games the gap reads 1.04 on average with the
        swings and 1.11 without, from 0.69 to 1.47; over 4,000 games 0.88 to 1.13. The bar
        stays.
    - **What's left.** The game's total still spreads less than in real games (63.1 against
      69.6 ± 3.3), and the rest is in the late windows and overtime: real games go to
      overtime more often (6.2% against 4.5%), and their plays late in each half go more
      with those in overtime (step 13). In the engine's games, more plays in normal times
      also go with fewer in the late windows than in real games (twice the covariance −3.4
      against −1.7), and in league play the late windows took back most of the swings' rise
      (in the replays little). The seconds after a play that leaves the clock running still
      spread less from game to game (1.8 s² against 2.2), and real teams' swings carry over
      to their next games, where the engine draws each game afresh around its habits.
      Against a strong opponent the engine's offences still run fewer plays than real ones
      (0.09 a point of the opponent's line against 0.01 ± 0.05): about half in plays a drive
      (+0.020 a point against +0.024 ± 0.006) and half in the pace (−0.071 seconds a play
      against −0.093 ± 0.016), mostly after a play that stops the clock (−0.018 against
      −0.066 ± 0.024). Real offences also pass more over the model against a strong opponent
      (+0.18 points a point, ± 0.05; the engine's +0.08), which step 8 found comes with the
      opposing offence's season level, partly carried by the defence's habits. And each
      game's tempo adds about 0.2 plays a game (gap 1).
13. **Close games late.** Done. Over all 2021–26 games real games went to overtime 6.2% of
    the time and the engine's 4.5%: its trailing offences tied fewer games at the end (in the
    last 30 seconds real ones scored to tie 3.4 times per 100 games, the engine's 1.8, and
    14.8% of real games ended 3 points apart against 11.5%). Offences a field goal would tie
    or put ahead let the clock run out on them, the trees that call pass or run missed two
    late states, timeouts came at the same moment whatever the score, and the late play pools
    counted each offence's strength twice. The engine now plays all four as real offences
    do, and its games go to overtime 5.2% of the time. Real games also tighten from 5:00 to
    2:00, which the engine's still do not: that comes from earlier in the fourth quarter
    (step 14).
    - **Where overtime comes from** (the engine's step 12 `teams` replays, four seeds; the
      figures on a field goal in hand, late plays and leaders from two of them):
      - **A field goal in hand.** An offence a field goal would tie or put ahead, at the
        opponent's 35 or closer in the last two minutes or overtime
        (`models.field_goal_in_hand`), does not let a running clock run out on it. After a
        play that left the clock running with under 10 seconds to go, real ones with a timeout
        called it 91% of the time (the defence called one or time ran out on the rest);
        without one, with 5 to 20 seconds to go, they spiked every time. The engine's called
        their timeout 57% of the time and spiked 44%, so time ran out on 46% of them with
        under 10 seconds left (real 11%, of 27 such plays). On drives that offences down 1–3
        began in the last two minutes, a snap inside the 35 led to a field goal try 86% of the
        time in real games and 56% in the engine's (and to a touchdown 10% of the time against
        30%). Real ones also kneel to set up the kick, which comes with 3 to 13 seconds left,
        and tied ones kneel late to play for overtime; the engine's knelt in the fourth
        quarter only when ahead.
      - **Pass or run.** The boosted trees, fitted on two seasons, see the last two minutes
        of a game through a few hundred plays a season and miss two states there (2021–26
        against the model of 2025–26): an offence ahead runs the clock (15% dropbacks, the
        model 23%), and one with a field goal in hand plays for the kick (44%, the model
        53%). Flags for the two states moved the trees only partway (to 20% and 50%).
      - **Timeouts.** In the last two minutes of a game a side behind calls its timeout as
        soon as the play ends, and one ahead lets the play clock run first: real offences
        from 2:00 to 0:31 let 4.4 seconds run on average when behind, 12 tied and 40 ahead,
        where the engine drew from all of them alike. An offence with a field goal in hand
        lets the clock run down before its timeout and kicks after it (with 20 to 40 seconds
        left when the play ended, 17 seconds on average, leaving 13; with 40 to 80, 30
        seconds); counted with the others, those offences had put the means at 6.8 seconds
        behind and 23 tied. Before then a defence behind calls at once (5 seconds on average
        in the fourth quarter before 5:00, 28 when ahead).
      - **Late plays counted strength twice.** Real plays late in each half come from
        offences better (ahead) or worse (behind) than those at other times: being ahead
        late goes with the line and with how the day has gone. The engine drew its late plays
        from them and then let the offence's own strength act on top, so a leading offence
        counted its edge twice and a trailing one its deficit. Replayed at their lines with
        league-average teams (three seeds of four replays; ± 0.005), the engine's offences in
        each late situation are this much better (+) or worse (−) than at other times on
        dropbacks: in the last five minutes ahead +0.11, down 0–16 −0.06 to −0.09 (tied about
        level, down 1–3 −0.03, down 4–8 −0.08, down 9–16 −0.14) and down 17 or more −0.22;
        before the half ahead +0.11 and not ahead −0.07. On runs, a third as much or less.
      - **One score down from 5:00 to 2:01.** Real offences there gain more than any others
        late: 6.8 yards a dropback in 2021–23 and again in 2024–26, against 5.2–5.4 for those
        tied then and 5.3–5.9 for those down 9–16, completing 57%. The engine drew theirs
        from the last five minutes down 0–16, and they gained 5.9.
      - **The tightening.** Real leaders by 1–8 at 5:00 scored 0.23 times a game by 2:00,
        the engine's 0.31, mostly on drives already under way at 5:00 (0.17 against 0.23).
        The engine's leaders that have the ball then are further on (at the opponent's 47,
        real 50; inside the 40 on 39% of them, real 33%): from 10:00 to 5:00 they gained 5.50
        yards a snap (real 5.24) and their trailers 5.33 (real 5.53). That is no rule of the
        last five minutes, so it is left for step 14.
    - **The change.**
      - With a field goal in hand (`models.field_goal_in_hand`, `KICK_RANGE` 35 yards), after
        a play that leaves the clock running, the engine's offence calls a timeout in the last
        30 seconds, or without one spikes in the last 20 (`models.KICK_SPIKE`) on first to
        third down, unless the defence calls one first. Near the end of the half it always
        snaps again before time runs out, and a kneel to set up the kick lets the play clock
        run, but not out (it stops 2 to 5 seconds short).
      - In the last five minutes of the game a side tied may kneel before fourth down, as
        often as the kneel model says real ones do, and so may one down 1–3 at the 35 or
        closer; such a kneel does not commit it to kneeling again.
      - The pass-or-run model has a shift in log-odds for each of `models.PASS_STATES`,
        fitted over all seasons so that the trees' chances give each state's real share
        (`models.fit_pass_shift`; ahead in the last two minutes −0.67, a field goal in hand
        −0.51; `GameModel.pass_shift`). `models.pass_logit` and `pass_chance` add it, so team
        habits are read against the chances the engine plays (`teams.team_pass`,
        `tendencies`).
      - The seconds before a timeout are drawn by the caller's score too: behind, tied or
        ahead, with an offence holding a field goal in hand a state of its own
        (`models.partial_bucket`, `N_PARTIAL_SCORED` buckets). A bucket short of rows borrows
        from the next score state up, and a field goal in hand from itself earlier first.
      - Before a late play is drawn, the offence's quality is lowered (or raised) by its late
        situation's part, as measured above (`models.LATE_QUALITY`; `GameModel.late_quality`).
        And offences down 1–8 with 5:00 to 2:01 left draw from a pool of their own
        (`models.LATE`, now six situations); its thin buckets borrow from the same bucket at
        other times, as the others' do (12 of its buckets have 60 plays or more, with 58% of
        its plays).
      - Models pickled before this step have no pass shifts, scored timeout pool, late
        quality or new pool, and play without them; the clock rules and kneels need no fitted
        parts and apply to them too.
    - **Results** (`teams`, four seeds each; step 12's figures on a field goal in hand, late
      plays and leaders from two of its seeds):

      | Over all 2021–26 games | Real | Step 12 | Step 13 |
      |------------------------|-----:|--------:|--------:|
      | Games that go to overtime | 6.2% | 4.5% | 5.2% |
      | Tied with 0:30 left | 11.7% | 6.6% | 7.6% |
      | Tying scores in the last 30 seconds, per 100 games | 3.4 | 1.8 | 2.4 |
      | Final margin of 1–3 points | 24.7% | 20.0% | 21.9% |
      | – of 3 points | 14.8% | 11.5% | 12.5% |
      | Final margin of 4–8 points | 28.6% | 30.7% | 28.4% |
      | Led by 4–8 at 5:00: tied at the end | 9.7% | 5.9% | 7.4% |
      | – the leader's points from then on | 2.24 | 2.63 | 2.35 |
      | – the trailer's | 3.62 | 3.22 | 3.55 |
      | A field goal in hand, under 10 s left after a play that left the clock running: own timeout (with one) | 91% | 57% | 72% |
      | – time ran out | 11% | 46% | 18% |
      | Down 1–3, a drive begun in the last 2:00 with a snap inside the 35: field goal tried | 86% | 56% | 70% |
      | – touchdown | 10% | 30% | 16% |
      | Down 1–8 from 5:00 to 2:01: yards a dropback | 6.7 | 5.9 | 6.2 |
      | Within 8 points at 5:00 | 48.1% | 49.3% | 48.1% |
      | – at 2:00 | 50.7% | 48.3% | 48.0% |
      | Led by 1–8 at 5:00: the leader's scores by 2:00, a game | 0.23 | 0.31 | 0.28 |

      Over four seeds of 3,104 games each, the rise in overtime is about 2.7 standard
      errors. In league play between average teams at the same lines (three seeds of 6,208
      games each) it was smaller, 4.9% to 5.1% (± 0.2). In overtime the game's total now
      spreads as in real games, and the rest as before:

      | Variance of the game's plays, beyond the lines | Real | Step 12 | Step 13 |
      |------------------------------------------------|-----:|--------:|--------:|
      | All (sd) | 69.6 ± 3.3 (8.34) | 63.1 (7.94) | 63.8 (7.99) |
      | – normal times | 31.0 | 31.0 | 30.0 |
      | – the late windows of each half | 22.7 | 21.0 | 20.4 |
      | – overtime | 12.7 | 11.0 | 13.0 |
      | – twice the late windows' covariance with overtime | 6.5 | 4.3 | 4.3 |
      | – twice normal times' with the late windows | −1.7 | −3.4 | −3.3 |
      | – twice normal times' with overtime | −1.6 | −0.8 | −0.5 |

      Gap 3: the two teams' plays correlate −0.55 (step 12 −0.56, real −0.49 ± 0.02; beyond
      both lines −0.55, −0.56 and −0.50), as S spreads a little more (sd 7.86; step 12 7.82,
      real 8.49 ± 0.20) and D a little less (14.68; 14.79, real 14.43 ± 0.3); `tendencies.
      pair_stats` reads −0.51 to −0.52 (step 12 −0.51 to −0.54, real −0.47 ± 0.02). Each
      offence's plays and tempo follow the lines as at step 12: no pooled slope moved by more
      than two standard errors (the most, the opponent's line on plays in normal times: −0.12
      a point; step 12 −0.08, real −0.04 ± 0.04).
    - Elsewhere (`check` and the box scores in the tables at the top; the known gaps):
      - `check` AUCs (five seeds): games 0.57 to 0.64 (step 12 0.59 to 0.68; with the same
        seeds −0.027 on average, ± 0.013), drives 0.570 to 0.587 (0.569 to 0.577), plays
        0.599 to 0.602 (0.599 to 0.610). Its 2025–26 games go to overtime 5.3% of the time
        (step 12 4.9%, real 5.8%), and the spreads of game totals and winning margins moved
        toward real games (13.8 and 13.75; step 12 13.6 and 13.5, real 14.0 and 13.9).
      - Box scores (four map seeds): AUC 0.51 to 0.52 (over eight subsamples of each run
        0.525, as step 12's). Points read 22.4 to 22.6 a team (step 12 22.2 to 22.4; the
        lines implied 22.4), and over all 2021–26 games 22.4 (step 12 22.3, real 22.6). A unit
        of quality is worth 6.5 to 6.8 points (step 12 6.6 to 6.8).
      - Habits (four seeds): the pass rates over expected in the last two minutes of the
        first half are reproduced 0.64 (step 12 0.57) and in the last five minutes of the game
        0.49 (0.45); ahead by 9 or more 0.44 (0.58; its seeds read 0.15 to 0.61, step 12's
        0.42 to 0.81). The rest moved within noise.
      - Team by team, on 2025–26 replayed as `check` does (one seed): the teams stray 40 on
        average against a chance level of 32 (step 12 40 against 27).
      - Gaps 1 and 2 (five seeds): 122.0 rush and pass plays in regulation (step 12 122.2,
        real 120.4), 21.4 drives (21.45) and 7.6 punts (7.7); over all 2021–26 games 122.6
        (122.6, real 122.3). Late in each half the timeouts and last snaps moved within noise
        (the known gaps above).
      - Gap 3's other correlations (four seeds): first downs −0.19 to −0.22 (step 12 −0.21
        to −0.23; real −0.15 ± 0.03), yards per play +0.04 to +0.10 (+0.04 to +0.09; real
        +0.06 ± 0.03), dropback shares −0.30 to −0.33 (−0.30 to −0.33; real −0.31 ± 0.02),
        no-huddle use −0.02 to −0.07 (−0.05 to −0.08; real −0.03 ± 0.03).
      - The engine is no slower: on a slower machine, timed in turn twice each, step 12's
        code took 7.5 to 10.6 seconds for 2,000 games and step 13's 8.1 to 10.3 (on average
        8.9 and 9.2), and fitting 42 to 43 seconds and 41 to 48.
      - Tests: the one-score late situation and `LATE_QUALITY`'s shape and signs; the pass
        states, a fitted shift that gives back each state's real dropback share on the 2025
        snaps (within 0.005) and known shifts drawn into synthetic snaps (within 0.15); the
        timeout buckets by score (only an offence has a field goal in hand, which borrows from
        itself first) and fitted runoffs that rise from behind to tied to ahead; and in 1,500
        simulated games, no offence with a field goal in hand that lets a running clock run
        in the last 30 seconds with a timeout left, or without one in the last 20 on first to
        third down without spiking, kicking or kneeling, while tied sides kneel in the fourth
        quarter and sides down 4 or more never do. The check that habits are read back net of
        the line now plays 2,400 games instead of 1,200: with each game's tempo drawn (step
        12), at 1,200 games its read-backs strayed past the bars on 4 of 13 seeds with step
        12's engine and 8 of 13 with step 13's (most often the no-huddle habits, to 0.20 in
        log-odds against a bar of 0.12), and on its own seed the defences' pass habit read
        0.07 off with step 13's against a bar of 0.06. Neither engine moved the read-backs on
        average (over 26 seeds the defences' habit read 0.014 and 0.025 low, ± 0.005; without
        the pass shifts or the late quality, 0.025 and 0.022). At 2,400 games none strayed on
        13 seeds with either engine, and the bars stay.
    - **What's left.** Games still go to overtime less often than real ones (5.2% against
      6.2%), as trailing offences still tie fewer late (2.4 tying scores per 100 games in the
      last 30 seconds, real 3.4). Drives that offences down 1–3 start in the last two minutes
      still run out of time more often (32% against 20%) and end in fewer field goal tries
      (28% against 40%), and the engine's offences with a field goal in hand come to the last
      10 seconds after a play that left the clock running nearly twice as often as real ones
      (3.1 times per 100 games against 1.7): real ones stop the clock sooner. Defences call
      fewer timeouts in the last two minutes (0.77 a game against 1.03; gap 2). The game's
      total still spreads less than in real games (63.8 against 69.6 ± 3.3): the late windows
      go with overtime less (twice the covariance 4.3 against 6.5) and against normal times
      more (−3.3 against −1.7). And the engine's games still don't tighten from 5:00 to 2:00,
      which comes from before 5:00 (step 14).
14. **Score effects through the fourth quarter.** Done. Real games tighten from 5:00 to 2:00
    (over all 2021–26 games within 8 points 48% of the time, then 51%) where the engine's did
    not (48% and 48%). Real plays follow the line through the fourth quarter by as much as the
    engine's do, and beyond the line the score barely moves how far they go. What the engine
    missed is how the score moves the calls: through the fourth quarter its leaders passed more
    than real ones and went to the line without a huddle more, its trailers far behind less,
    and after a timeout or the two-minute warning its offences hurried where real ones huddle.
    The engine now plays these as real offences do. Its leaders by 1–8 at 5:00 gain a little
    less from 10:00 to 5:00 and run more from 5:00 to 2:00, but its games still don't tighten
    (within 8 points 49% and 48% of the time): from 5:00 on, its trailers one score down score
    less than real ones. And box-score points fell a little (22.2 a team; step 13 22.5), mostly
    through the QualityMap. Both are left for step 15.
    - **Where it comes from** (real 2021–26 games against the engine's step 13 `teams` replays,
      four seeds):
      - **Plays beyond the line.** Take each snap's value over expected: the yards to the next
        snap, 25 more for a touchdown and 20 fewer for a turnover (`models.play_value`), less
        what the engine's pool expects of the snap. In every window of the game it follows the
        offence's line by about 0.08 a point of the spread, in real games and the engine's
        alike (from 10:00 to 5:00 in the fourth quarter 0.08 ± 0.015 and 0.09). Beyond the line
        the score barely shows. In the fourth quarter before 5:00, real offences down 17 or
        more did worse on dropbacks than offences within 8 points at the same line (−1.0 a
        dropback, ± 0.25; −0.9 in 2021–23 and −1.15 in 2024–26; the engine's −0.3) and better
        on runs (+0.7 ± 0.3; the engine's −0.1), and no other margin moved by more than about
        two standard errors. What the day has shown counts for more in real games: from 15:00
        to 10:00 an offence's snaps gain 0.23 of the value its earlier snaps averaged beyond
        expectation (± 0.05; the engine's 0.09), and from 10:00 to 5:00 0.19 (0.14). But
        leaders have mostly played well, so that would widen real games late, not tighten
        them. These are left as they are.
      - **Pass or run.** Through the fourth quarter the trees, with what each game's line adds
        in the engine, miss the score in five more states (2021–26, in log-odds, with 2021–23
        and 2024–26 apart). Before 5:00 an offence down 9 or more passed more than they say
        (+0.13; +0.11 and +0.16) and one ahead less (−0.11; −0.11 and −0.11). From 5:00 to 2:01
        one down 9 or more passed more still (+0.34; +0.56 and +0.13) and one ahead less
        (−0.17; −0.22 and −0.12). In the last two minutes one behind without a field goal in
        hand passed more (+0.33; +0.43 and +0.23). The engine's leaders dropped back on 31.7%
        of their snaps from 5:00 to 2:01 (real 28.6%) and on 48.3% before 5:00 (46.8%). Fitted
        without the line's part, which the trees leave out, the shifts before 5:00 come to
        +0.06 and −0.06: favourites lead more often than underdogs, so the line would count
        twice.
      - **No huddle.** The offence's choice (huddle, hurry, spike or timeout) misses the score
        the same way. From 5:00 to 2:01 an offence ahead went to the line without a huddle on
        1.3% of its snaps (the model 2.6%, the engine 2.6%) and one tied on 5.0% (the engine
        7.7%). In the last two minutes one ahead never did (none of 1,249 snaps; the model
        0.8%). Before 5:00 one up 9 or more hurried on 3.2% (4.8%) and one down 17 or more on
        39% (32%: offences far behind are mostly underdogs, whose lines take from their
        no-huddle use in the engine). And the engine's offence chose to hurry when a play
        ended, and kept that choice through a timeout or the two-minute warning before the
        snap. So it hurried after 17% of the defence's timeouts and 21% of the warnings, where
        real offences huddle (0.2% and 0.08%), and after 0.8% of possessions' first snaps and
        1.7% of quarters' (0.09% and 0.04%).
      - **Waits cut short.** The time between snaps comes from real waits in the same
        situation. But a play that ends within 45 seconds before the two-minute warning, or the
        end of the first or third quarter, may have its wait cut short there, and the log keeps
        only the waits that ended first. After 92% of such plays by an offence up 1–8 from 5:00
        to 2:01 the wait ran into the warning. Before the rest it waited 19 seconds for a
        huddled snap, against 37 after plays that ended sooner. In 2025–26 those few took 0.6
        seconds off the mean wait the engine drew there. Between a play that left the clock
        running and their next huddled snap, the engine's leaders up 1–8 from 5:00 to 2:01 let
        34.1 seconds run (real 36.4).
    - **The change.**
      - Five more `models.PASS_STATES`, seven in all: down 9 or more and ahead in the fourth
        quarter before 5:00, the same from 5:00 to 2:01, and behind in the last two minutes
        without a field goal in hand. Their shifts, and step 13's two, are fitted over what
        each snap's line adds to an average offence's log-odds of a dropback in the engine
        (`teams.pass_offsets`). `teams.with_line_offsets` puts that in the log `models.fit` is
        given (its `pass_offset` column), as `check` and `teams` now do. Over 2021–26: ahead in
        the last two minutes −0.69, a field goal in hand −0.53, down 9 or more before 5:00
        +0.13, ahead −0.11, down 9 or more from 5:00 to 2:01 +0.34, ahead −0.17, and behind in
        the last two minutes +0.33.
      - The offence's choice has a shift in log-odds to going to the line without a huddle in
        each of `models.HURRY_STATES` (`GameModel.hurry_shift`). It is fitted the same way,
        over what each snap's line and home field add (`teams.hurry_offsets`, outside the late
        windows): before 5:00 down 17 or more +0.25, down 9–16 +0.05 and up 9 or more −0.25;
        from 5:00 to 2:01 down 9 or more +0.11, tied −0.40 and ahead −0.70; and ahead in the
        last two minutes −4 (the bound: none hurried). The engine adds it
        (`models.hurry_shift_of`), and `teams.team_tempo` reads each team's no-huddle habit
        over it.
      - After a timeout or the two-minute warning, and before the first snap of a possession or
        a quarter, the offence huddles (`models.before_snaps` marks these snaps `fresh`). The
        choice model is fitted on the other snaps, so its timeouts are theirs too. Before a
        possession's or a quarter's first snap, real offences call a timeout on 0.14% of them
        outside the late windows and 0.64% inside, a sixth of the model's chances there. So
        before those snaps the offence's chance of a timeout is shifted by
        `GameModel.start_timeout` (−1.75 over 2021–26; `models.fit_start_timeout`). Without the
        shift, the engine's offences called 0.30 timeouts a game there (real 0.05).
      - The tempo pool leaves out the waits after plays that end within 45 seconds before the
        two-minute warning or the end of the first or third quarter (`models.wait_cut_short`).
        The engine's own waits run into the warning.
      - Models pickled before this step have no no-huddle shifts and no shift before a first
        snap, and play without them. Their pass shifts cover step 13's two states only.
    - **Results** (`teams`, four seeds each; the shares of snaps from two seeds each):

      | Over all 2021–26 games | Real | Step 13 | Step 14 |
      |------------------------|-----:|--------:|--------:|
      | Within 8 points at 10:00 | 48.2% | 49.1% | 49.0% |
      | – at 5:00 | 48.1% | 48.2% | 49.2% |
      | – at 2:00 | 50.7% | 48.1% | 48.4% |
      | Margin given back from 10:00 to 5:00, a point of the margin at 10:00 | 0.049 ± 0.010 | 0.020 | 0.034 |
      | – from 5:00 to 2:00 | 0.041 ± 0.009 | 0.029 | 0.025 |
      | Led by 1–8 at 5:00: the leader's scores by 2:00, a game | 0.23 | 0.28 | 0.27 |
      | – on drives begun before 5:00 | 0.17 | 0.21 | 0.20 |
      | – with the ball at 5:00, inside the opponent's 40 | 33% | 38% | 36% |
      | – yards a snap from 10:00 to 5:00: the leader | 5.24 | 5.43 | 5.34 |
      | – the trailer | 5.53 | 5.36 | 5.31 |
      | – from 5:00 to 2:00, the leader's runs, of its snaps | 56% | 54% | 57% |
      | – seconds between the leader's snaps | 23.5 | 22.4 | 23.2 |
      | – seconds the leader let run before a huddled snap, after a play that left the clock running | 36.4 | 34.1 | 35.05 |
      | Led by 1–3 at 5:00: the leader's points from then on | 2.75 | 2.73 | 2.70 |
      | – the trailer's | 3.57 | 3.35 | 3.26 |
      | Led by 4–8 at 5:00: the leader's points from then on | 2.24 | 2.35 | 2.28 |
      | – the trailer's | 3.62 | 3.55 | 3.26 |
      | Games that go to overtime | 6.2% | 5.2% | 5.0% |
      | Tying scores in the last 30 seconds, per 100 games | 3.4 | 2.4 | 2.2 |
      | Final margin of 1–3 points | 24.7% | 21.9% | 21.5% |

      The leaders now play as real ones do, but the margin's path barely moved: the trailers
      score less from 5:00 on (step 15). By the state of the score through the fourth quarter,
      and after each break:

      | Share of snaps | Real | Step 13 | Step 14 |
      |----------------|-----:|--------:|--------:|
      | Dropbacks: ahead, last 2:00 | 15.0% | 16.7% | 16.5% |
      | – a field goal in hand | 44.0% | 45.5% | 43.0% |
      | – down 9 or more, fourth quarter before 5:00 | 77.5% | 76.0% | 78.1% |
      | – ahead, fourth quarter before 5:00 | 46.8% | 48.3% | 46.7% |
      | – down 9 or more, 5:00 to 2:01 | 87.4% | 85.0% | 88.0% |
      | – ahead, 5:00 to 2:01 | 28.6% | 31.7% | 28.3% |
      | – behind, last 2:00 | 88.2% | 86.0% | 88.5% |
      | No huddle: down 17 or more, fourth quarter before 5:00 | 38.9% | 32.1% | 36.6% |
      | – down 9–16, fourth quarter before 5:00 | 26.0% | 24.6% | 25.1% |
      | – up 9 or more, fourth quarter before 5:00 | 3.2% | 4.8% | 3.7% |
      | – down 9 or more, 5:00 to 2:01 | 45.1% | 42.2% | 43.7% |
      | – tied, 5:00 to 2:01 | 5.0% | 7.7% | 5.6% |
      | – ahead, 5:00 to 2:01 | 1.3% | 2.6% | 1.5% |
      | – ahead, last 2:00 | 0 | 0.5% | 0 |
      | No huddle after a timeout by the defence (four seeds each) | 0.20% | 16.9% | 0 |
      | – after the two-minute warning | 0.08% | 20.8% | 0.8% |
      | – on a possession's first snap | 0.09% | 0.84% | 0 |
      | – on a quarter's first snap | 0.04% | 1.67% | 0 |

      After the warning, step 14's are snaps logged at 2:00 that came a fraction of a second
      before it (the log keeps whole seconds). The game's total of plays spreads a little less
      (its four seeds read 58.2 to 63.5), as the late windows go with overtime a little less:

      | Variance of the game's plays, beyond the lines | Real | Step 13 | Step 14 |
      |------------------------------------------------|-----:|--------:|--------:|
      | All (sd) | 69.6 ± 3.3 (8.34) | 63.8 (7.99) | 61.1 (7.82) |
      | – normal times | 31.0 | 30.0 | 30.2 |
      | – the late windows of each half | 22.7 | 20.4 | 19.6 |
      | – overtime | 12.7 | 13.0 | 12.0 |
      | – twice the late windows' covariance with overtime | 6.5 | 4.3 | 3.6 |
      | – twice normal times' with the late windows | −1.7 | −3.3 | −2.5 |
      | – twice normal times' with overtime | −1.6 | −0.5 | −1.8 |

      Gap 3: the two teams' plays correlate −0.57 (step 13 −0.55, real −0.49 ± 0.02; beyond
      both lines −0.57, −0.55 and −0.50), as S spreads a little less (sd 7.70; step 13 7.84,
      real 8.49 ± 0.20) and D a little more (14.72; 14.61, real 14.43 ± 0.3);
      `tendencies.pair_stats` reads −0.53 to −0.55 (step 13 −0.51 to −0.52, real −0.47 ±
      0.02). The two teams' dropback shares now correlate −0.355 to −0.366 (step 13 −0.30 to
      −0.33, real −0.31 ± 0.02), though in each part of the game about as in real games (two
      seeds each): in the first three quarters −0.06 to −0.08 (step 13 −0.07 to −0.08, real
      −0.04), in the fourth quarter before 5:00 −0.39 (−0.31 to −0.36, real −0.38) and from
      5:00 on, with overtime, −0.65 to −0.66 (−0.62 to −0.63, real −0.64). Each offence's plays
      follow the lines as at step 13: no pooled slope moved by more than about two and a
      quarter standard errors (the most, the offence's own line on interceptions per 100
      passes: −0.037 a point; step 13 −0.058, real −0.045).
    - Elsewhere (`check` and the box scores in the tables at the top; the known gaps):
      - `check` AUCs (five seeds): games 0.58 to 0.63 (step 13 0.57 to 0.64; with the same
        seeds −0.010 on average, ± 0.009), drives 0.563 to 0.578 (0.570 to 0.587), plays
        0.597 to 0.605 (0.599 to 0.602). Its 2025–26 games go to overtime 5.6% of the time
        (step 13 5.3%, real 5.8%), and the spreads of game totals and winning margins read
        13.6 and 13.7 (13.8 and 13.75, real 14.0 and 13.9).
      - Box scores (four map seeds): AUC 0.50 to 0.54 (over eight subsamples of each run
        0.519; step 13's 0.525). Points fell: the four runs read 22.2 to 22.35 a team, each
        below step 13's with the same map seed by 0.07 to 0.43 (0.30 on average; the lines
        implied 22.4), and over all 2021–26 games 22.2 (`teams`, four seeds; step 13 22.4,
        real 22.6), in the first three quarters (two seeds each: 0.04 to 0.09 fewer a
        quarter; the fourth quarter and overtime level). Between teams of fixed quality,
        league games score as before (three pairs of qualities, within 0.15 points a game).
        But the QualityMap, fitted on league games with styles drawn at random, now rates the
        replayed offences lower: on map seeds 0 and 2, 0.024 and 0.033 lower in quality than
        with the new pass and no-huddle shifts taken out (seed 0's points 22.21 against
        22.63; without the pass shifts alone, 22.56). Replayed on seed 0 with one engine's map
        and the other's play, step 14's play on the map without the shifts scored 22.58 and
        the other way round 22.43: most of the drop is in the map. A unit of quality is worth
        6.6 to 6.7 points (step 13 6.5 to 6.8). The rest moved within noise.
      - Habits (four seeds): the pass rates over expected in the last two minutes of the
        first half are reproduced 0.62 (step 13 0.64), in the last five minutes of the game
        0.45 (0.49), ahead by 9 or more 0.51 (0.44) and behind by 9 or more 0.61 (0.74; its
        seeds read 0.39 to 0.78, step 13's 0.69 to 0.80). The rest moved within noise.
      - Team by team, on 2025–26 replayed as `check` does (one seed): the teams stray 38 on
        average against a chance level of 30 (step 13 40 against 32).
      - Gaps 1 and 2 (five seeds): 121.9 rush and pass plays in regulation (step 13 122.0,
        real 120.4), 21.3 drives (21.4) and 7.6 punts (7.6); over all 2021–26 games 122.3
        (122.6, real 122.3). Offences call a few more timeouts before the late windows (1.29
        a game; step 13 1.23, real 1.19): over all 2021–26 games 1.18 a game on snaps other
        than a possession's or a quarter's first (step 13 1.07 to 1.14, real 1.13) and 0.02
        to 0.03 on those (0.035 to 0.04, real 0.026). The rest of the end of each half moved
        within noise (the known gaps above).
      - Gap 3's other correlations (four seeds): first downs −0.17 to −0.23 (step 13 −0.19
        to −0.22; real −0.15 ± 0.03), yards per play +0.05 to +0.09 (+0.04 to +0.10; real
        +0.06 ± 0.03), no-huddle use −0.05 to −0.06 (−0.02 to −0.07; real −0.03 ± 0.03).
      - The engine is about as fast: timed in turn twice each, step 13's code took 6.4 to 7.8
        seconds for 2,000 games and step 14's 6.8 to 8.5 (on average 7.3 and 7.5), and
        fitting 39 to 42 seconds and 41 to 43.
      - Tests: the seven pass states and seven no-huddle states, and known shifts drawn into
        synthetic snaps recovered (within 0.15); a start-timeout shift that gives back the
        real share before possessions' and quarters' first snaps (within 0.0001), and none
        in models pickled before this step; the waits cut short; each snap's pass offset is
        the line's part of its game plan; and in 300 simulated games, no hurry after a break,
        no-huddle use on the other snaps within 0.02 of real (over 12 seeds 0.007 below, sd
        0.003) and timeouts before the first snaps within 0.003 of real (over 12 seeds 0.0002
        below, sd 0.0007; without the shift 0.007 above), and leaders that never hurry in the
        last two minutes. `test_offence_choices` now fits on two seasons: with one, the spike
        chance with no timeouts left late in a half ran from 0.04 to 0.24 over fit seeds
        against a bar of 0.15, with two from 0.32 to 0.44. The bar stays.
    - **What's left.** The engine's games still don't tighten from 5:00 to 2:00 (within 8
      points 49% and 48% of the time; real 48% and 51%), and they go to overtime less often
      (5.0% against 6.2%). From 5:00 on, trailing offences one score down score less than real
      ones: down 4–8, 3.26 points against 3.62, and down 1–3, 3.26 against 3.57. Their drives
      down 4–8 from 5:00 to 2:01 gain 6.1 yards a dropback (real 6.8) and score 2.30 points
      (real 2.69), with fewer touchdowns (32% against 38%) and more ending on downs (33%
      against 26%). Leaders up 1–8 still score more on drives under way at 5:00 (0.20 a game
      against 0.17). Box-score points fell below the lines (22.2 a team against 22.4), mostly
      through the QualityMap. The two teams' dropback shares correlate more than in real games
      (−0.36 against −0.31), though each part of the game matches. And first-half drives from
      the offence's own 40 or worse still score less often (27.5% against 35.6%; gap 2).
15. **Trailing offences late, and the map's level.** Done. From 5:00 on, the engine's trailers
    one score down scored less than real ones, and what set them apart was mostly the clock.
    In the last two minutes of each half the engine drew each wait between snaps from its
    whole window, where real waits shorten as the time runs down, and an offence one score
    behind let a running clock run out on it with 10 to 35 seconds left, which real ones all
    but never do. The engine now draws those waits from the real ones nearest the same seconds
    left, and such an offence snaps again while it has 10 seconds or more. Its trailers score
    more from 5:00 on (down 1–3, 3.41 points; step 14 3.26, real 3.57; down 4–8, 3.39; 3.26,
    real 3.62), but its games still don't tighten. The QualityMap's league and the replays
    part in the habits: the league drew them with about twice the variance that teams are
    replayed with, and scoring bends with them, so the map gave teams whose lines implied 18
    to 22 points too little and those at 26 to 28 too much. Its league now draws them a little
    wider than the replayed teams. Its level was mostly chance: box-score points read 22.1 to
    22.5 a team (22.3 on average; step 14 22.2; the lines implied 22.4), and over all 2021–26
    games 22.4 (step 14 22.2, the lines 22.3).
    - **Where it comes from** (real 2021–26 games against the engine's step 14 `teams`
      replays, four seeds; the map on 2025–26 replayed 32 times a game on each of four map
      seeds, with the step 15 engine):
      - **The clock.** In the last two minutes of each half the engine drew each wait from the
        recent seasons' waits in its window and score group alike (`models.tempo_bucket`).
        Real waits there shorten as the time runs down, the same in every pair of seasons: in
        the fourth quarter, after a play that left the clock running with 91 to 120 seconds
        left, a huddled snap came after 33 to 34 seconds and a hurried one after 18.0, and
        with 31 to 60 left after 22 to 24 and 16.7 to 16.9. The engine's offences down 1–8
        with a timeout left waited 24.3 seconds for a huddled snap with 90 to 120 left (real
        30.2) and 28.5 with 45 to 60 (real 17.6, on six snaps), and 17.3 for a hurried one
        with 30 to 45 left (15.7). Leaders' huddled waits in the last two minutes held from
        season to season too (up 1–8: 32.9, 32.4 and 33.0 seconds in 2021–22, 2023–24 and
        2025–26). And with 10 to 35 seconds left after a play that left the clock running, a
        real offence one score behind let the time run out after 1 of 205 such plays (none of
        the 105 with a timeout left). Without a timeout, the engine's let it run out after 18%
        with 10 to 20 seconds left and 8% with 20 to 35: its model of snapping again near the
        end of a half (`GameModel.half_end`) is fitted on the second quarter and the fourth
        together, where many offences let the time go (before the half deep in their own end,
        and in the fourth quarter two scores down). With under 10 seconds left most real ones
        without a timeout can't snap again (85% ran out; the engine 66%).
      - **Plays and fourth downs.** From the third quarter to 2:01, with the line held, real
        offences down 4–8 gained 0.4 yards a dropback more than the play pool's situations
        give in the first three quarters, and the engine's 0.2 less (each ± about 0.2). But
        real leaders by 1–8 gained 0.3 more too (the engine's 0.1 less) and tied offences 0.1
        less (0.1 more), and the trailers' edge was 0.2 in 2021–23 and 0.6 in 2024–26. Per
        point of line both gain 0.19 a dropback. No shift by the score fits all of it, so the
        plays are left as they are. From 5:00 to 2:01 real offences down 4–8 went for it on
        69% of fourth downs in field-goal range (the engine's 59%), 85% between the opponent's
        38 and 50 (86%) and 37% in their own half (46%), and converted 56% of those in
        field-goal range (47%): within noise on 26 to 74 real fourth downs a cell, so these
        are left too.
      - **The map's league.** The QualityMap is fitted on 40,000 league games with qualities
        and habits drawn at random, the habits from the spread of real teams' raw habits
        (`STYLE_SD`). But `replay` and `teams` play them shrunk toward the league
        (`teams.team_style`), plus each game's plan (`teams.game_plans`): over 2021–26
        replayed teams' habits, each over its STYLE_SD and squared, came to 0.51 of the
        league's on average (from 0.21 for the run edges to 0.95 for hurrying when behind).
        How scoring bends with quality depends on the habits, so the map's quality curve was
        fitted where real teams don't play. On 2025–26 its misses by bands of lines formed a U
        (table below): teams whose lines implied 18 to 22 points scored 0.33 under them and
        those at 26 to 28 0.36 over, the same way on each map seed (the shape's χ² 25 to 40 on
        six degrees of freedom). Cubic terms in quality did not take it away. The level moves
        with the map's seed (−0.21 to +0.03 points a team, −0.05 on average), and the box
        scores replay each game four times with the same draws whatever the seed, so their
        22.2 a team at step 14 was mostly the replays' own chance (about ± 0.15).
    - **The change.**
      - In the last two minutes of each half (`models.LATE_TEMPO_WINDOWS`), the tempo pool
        keeps the waits of all 2021–26 seasons, each with the seconds left when the play
        ended, and the engine draws from those of its bucket nearest its own seconds left: the
        nearest fifth, and at least 30 (`models.TEMPO_NEAR`, through `build_pool`'s `near`, as
        the play pools draw nearest the ball). Elsewhere the waits still come from the recent
        seasons. Models pickled before this step draw as before.
      - An offence one score behind (1–8) in the fourth quarter with 10 seconds or more left
        always snaps again before a running clock runs out (`models.chasing`,
        `CHASE_SECONDS`), as one with a field goal in hand does (step 13).
      - The QualityMap's league draws each habit at 1.2 times its root mean square over
        2021–26 games as `replay` plays them, with each season's team styles and each game's
        plan (`teams.QualityMap.STYLE_SD`): a little wider than the replayed teams, so that it
        still reaches those furthest out. Most habits are drawn 7% to 27% narrower than
        before; two-point tries, going for it late, the run edges and, on third and fourth
        with 7 or more to go, throws at or behind the line and deep 36% to 45% narrower; the
        tempo habits, shotgun runs and the long downs' sacks and scrambles as wide, and
        hurrying when behind 20% wider.
    - **Results** (`teams`, four seeds each):

      | Over all 2021–26 games | Real | Step 14 | Step 15 |
      |------------------------|-----:|--------:|--------:|
      | Led by 1–3 at 5:00: the trailer's points from then on | 3.57 | 3.26 | 3.41 |
      | – the leader's | 2.75 | 2.70 | 2.63 |
      | – tied before the last play of regulation | 10.8% | 8.7% | 9.7% |
      | Led by 4–8 at 5:00: the trailer's points from then on | 3.62 | 3.26 | 3.39 |
      | – the leader's | 2.24 | 2.28 | 2.46 |
      | – tied before the last play of regulation | 9.7% | 7.5% | 6.5% |
      | Led by 9–16 at 5:00: the trailer's points from then on | 3.49 | 3.18 | 3.39 |
      | Down 4–8, drives begun from 5:00 to 2:01: points a drive | 2.69 | 2.30 | 2.24 |
      | – touchdowns | 38% | 32% | 31% |
      | – ended on downs | 26% | 33% | 33% |
      | – yards a dropback from 5:00 to 2:01 | 6.83 | 6.08 | 6.28 |
      | Down 1–8, no timeout left, the clock running with 10–20 seconds left: ran out | 2% | 18% | 0.5% |
      | – spiked | 84% | 56% | 52% |
      | – with 20–35 seconds left: ran out | 0 | 8% | 0.2% |
      | Down 1–8 with a timeout left, fourth quarter: seconds before a huddled snap, 90–120 left | 30.2 | 24.3 | 28.4 |
      | – 45–60 left (six real snaps) | 17.6 | 28.5 | 16.5 |
      | – before a hurried snap, 30–45 left | 15.7 | 17.3 | 15.2 |
      | Within 8 points at 5:00 | 48.1% | 49.2% | 48.7% |
      | – at 2:00 | 50.7% | 48.4% | 48.5% |
      | – before the last play of regulation | 53.6% | 51.5% | 51.9% |
      | Margin given back from 10:00 to 5:00, a point of the margin at 10:00 | 0.049 ± 0.010 | 0.034 | 0.027 |
      | – from 5:00 to 2:00 | 0.041 ± 0.009 | 0.025 | 0.030 |
      | Led by 1–8 at 5:00: the leader's scores by 2:00 on drives begun before 5:00, a game | 0.17 | 0.20 | 0.22 |
      | – with the ball at 5:00, inside the opponent's 40 | 33% | 36% | 40% |
      | – seconds the leader let run before a huddled snap, after a play that left the clock running | 36.40 | 35.05 | 34.99 |
      | Games that go to overtime | 6.2% | 5.0% | 5.1% |
      | Tying scores in the last 30 seconds, per 100 games | 3.4 | 2.2 | 2.3 |
      | Final margin of 1–3 points | 24.7% | 21.5% | 21.5% |

      The trailers score more from 5:00 on, but their drives down 4–8 begun from 5:00 to 2:01
      still score less than real ones. With no timeout left and 10 to 20 seconds to go they
      now snap again where they let the time run out, but spike less than real ones, and their
      last drives still run out more often (down 4–8, 34% of them against 20%; down 1–3, 28%
      against 20%). Ties before the last play of regulation, overtime and the final margins
      barely moved. And leaders up 4–8 at 5:00 scored more from then on, on drives under way
      at 5:00 (1.23 points a game; step 14 1.13, real 1.07) and begun before 2:00 (0.81; 0.71,
      real 0.77). The map, on 2025–26 replayed 32 times a game (points less the line, a team;
      the bands' misses each ± 0.12 to 0.22 on one seed, alike from seed to seed):

      | Lines implied | Team-games | League habits as before | Step 15 |
      |---------------|-----------:|------------------------:|--------:|
      | 18 points or fewer | 128 | +0.42 | +0.52 |
      | 18–20 | 129 | −0.33 | +0.02 |
      | 20–22 | 176 | −0.34 | −0.05 |
      | 22–24 | 184 | −0.12 | 0.00 |
      | 24–26 | 165 | −0.09 | +0.01 |
      | 26–28 | 81 | +0.36 | +0.19 |
      | More than 28 | 67 | +0.13 | −0.14 |
      | All, four map seeds | 930 | −0.05 (−0.21 to +0.03) | +0.07 (−0.06 to +0.22) |
      | Shape by seed (χ², six degrees of freedom) | | 25 to 40 | 7 to 20 |

      Most of the new shape's χ² is at the lowest lines. By the spread, underdogs by 7 or more
      now score 0.48 over their lines (before 0.15): with the bend gone, the reach at the
      bottom shows (gap 5). By the total, each band is within 0.16 (before 0.20). At neutral
      habits both maps expect a little more than league games score: two teams of quality
      −0.15 score 22.33 points each over 20,000 games, where the old map expects 22.54 and the
      new 22.51.
    - Elsewhere (`check` and the box scores in the tables at the top; the known gaps):
      - `check` AUCs (five seeds): games 0.58 to 0.63 (step 14 0.58 to 0.63; with the same
        seeds +0.012 on average, ± 0.018), drives 0.567 to 0.577 (0.563 to 0.578), plays 0.594
        to 0.605 (0.597 to 0.605). Its 2025–26 games score 45.0 points (step 14 44.9; the
        lines 44.8, real 46.0) and go to overtime 5.8% of the time (5.6%, real 5.8%), and the
        spreads of game totals and winning margins read 13.8 and 13.65 (13.6 and 13.7, real
        14.0 and 13.9).
      - Box scores (four map seeds): AUC 0.48 to 0.53 (over eight subsamples of each run
        0.518; step 14's 0.519). Points read 22.07 to 22.48 a team (step 14 22.21 to 22.35;
        the lines implied 22.4), with the offences' mean quality −0.11 to −0.13 (−0.13 to
        −0.17), and over all 2021–26 games 22.44 (`teams`, four seeds; step 14 22.23, the
        lines 22.30, real 22.57). A unit of quality is worth 6.7 points (6.6 to 6.7). The rest
        moved within noise.
      - Habits (four seeds): the pass rates over expected in the last two minutes of the first
        half are reproduced 0.63 (step 14 0.62), in the last five minutes of the game 0.47
        (0.45), ahead by 9 or more 0.66 (0.51; its seeds read 0.58 to 0.77) and behind by 9 or
        more 0.69 (0.61). The rest moved within noise.
      - Team by team, on 2025–26 replayed as `check` does (one seed): the teams stray 39 on
        average against a chance level of 34 (step 14 38 against 30).
      - Gaps 1 and 2 (five seeds): 121.8 rush and pass plays in regulation (step 14 121.9,
        real 120.4), 21.4 drives (21.3) and 7.7 punts (7.6); over all 2021–26 games 122.4
        (122.3, real 122.3). First-half drives from the offence's own 40 or worse with 0:45 to
        2:00 left score a little more often and run out less, as the first half's late waits
        follow the seconds left too: over all 2021–26 games 28% and 17% (26.5% and 19%; real
        33% and 14%). Spikes 0.29 a game (0.27, real 0.32). The rest of the end of each half
        moved within noise (the known gaps above).
      - Gap 3 (four seeds): the two teams' plays correlate −0.51 to −0.55
        (`tendencies.pair_stats`; step 14 −0.53 to −0.55, real −0.47 ± 0.02), their dropback
        shares −0.34 to −0.37 (−0.355 to −0.366, real −0.31 ± 0.02), first downs −0.18 to
        −0.23 (−0.17 to −0.23; real −0.15 ± 0.03), yards per play +0.05 to +0.09 (+0.05 to
        +0.09; real +0.06 ± 0.03) and no-huddle use −0.04 to −0.07 (−0.05 to −0.06; real −0.03
        ± 0.03). The game's plays spread as at step 14 (variance 59.8 to 63.1, 61.1 on
        average; step 14 61.1, real 69.6 ± 3.3), the late windows' part 19.8 to 20.2 (19.6;
        real 22.7).
      - The engine is about as fast: timed in turn four times each, step 14's code took 7.2 to
        8.8 seconds for 2,000 games and step 15's 7.2 to 9.7 (on average 7.8 and 8.2, and 7.4
        and 7.3 in the last round; a profile puts the new draws and checks at under 1% of the
        engine's time), and fitting 36 to 40 seconds and 38 to 42.
      - Tests: late waits follow the seconds left (in the fourth quarter down 1–8, and before
        the half down and up 1–8, a huddled wait drawn with 100 seconds left runs more than 5
        seconds longer than one drawn with 40, on a model fitted on two seasons: on one, the
        fourth quarter's bucket has too few waits and borrows another's); in 400 simulated
        games with no chance of snapping again near the end of a half, every play by an
        offence down 1–8 that ends with 12 to 25 seconds left in the fourth quarter is
        followed by another snap, while some tied offences' games end on the play; and the
        QualityMap's league draws every habit the engine plays.
    - **What's left.** The engine's games still don't tighten from 5:00 to 2:00 (within 8
      points 49% and 48.5% of the time; real 48% and 51%), and they go to overtime less often
      (5.1% against 6.2%), with fewer tying scores in the last 30 seconds (2.3 per 100 games
      against 3.4). Trailing offences' last drives run out more often than real ones' (down
      4–8, 34% against 20%): without a timeout left, their plays in the last 30 seconds stop
      the clock less often (54% against 66%), ending in bounds short of a first down more
      often (completions 15% against 8%, runs 8.6% against 3.8%), and with 10 to 20 seconds
      left they spike less (52% against 84%). Their drives down 4–8 from 5:00 to 2:01 still
      score 2.24 points (real 2.69). Leaders up 4–8 at 5:00 now score more than real ones from
      then on (2.46 points against 2.24), and those up 1–8 have the ball at 5:00 inside the
      opponent's 40 more often (40% against 33%). With the map's bend gone, the lowest lines
      show the engine's reach more (gap 5): over all 2021–26 games, teams at 16 points or
      fewer score 1.2 over their lines.
16. **The last drive.** Done. In the last minute of each half an offence with no timeout left
    that needs the clock stopped (before the half at any score; in the fourth quarter and
    overtime tied or down 1–8, without a field goal in hand) played as at any other time: in
    the last 15 seconds it ran on 13% of its snaps (real 8%), threw deep on 10% of its
    dropbacks (real 20%) and at or behind the line on 15% (5%), and 61% of its dropbacks
    stopped the clock (real 87%). Real offences there throw deeper and get out of bounds, the
    same in each pair of seasons. The engine now tilts such an offence's endings toward real
    ones' in its state, keeps a dropback that would leave the clock running only as often as
    real ones there leave it running (drawing another of the same look and ending otherwise),
    keeps the better of two plays only between plays that leave the clock alike, and gives the
    state a pass-or-run shift of its own. Its dropbacks in the last 15 seconds now stop the
    clock 84.5% of the time and in the 15 before 66% (real 87% and 68%), and its trailers'
    last drives run out less often (down 4–8, 28% of them; step 15 34%, real 20%; down 1–3,
    25%; 28%, real 20%). Games go to overtime a little more often (5.3%; 5.1%, real 6.2%),
    with a few more tying scores in the last 30 seconds (2.45 per 100 games; 2.3, real 3.4).
    Down 1–3, what is left of the last drive is mostly the kick: the engine tries a field goal
    on 29% of its last drives (real 40%).
    - **Where it comes from** (real 2021–26 games against the engine's step 15 `teams`
      replays, four seeds):
      - **The clock.** In the last minute of a half, an offence with no timeout left that
        wants another snap can stop the clock only with its play. Over 2021–26 such offences
        (Hail Marys left out) stopped it with 87% of their dropbacks in the last 15 seconds,
        68% with 16 to 30 left and 60% with 31 to 60 (the engine's 61%, 56% and 54%), and ran
        on 8%, 5% and 4% of their snaps (13.5%, 9.4% and 8.0%). Before the half and at the end
        of the game alike: in the last 15 seconds 90%, 87% and 92% of the dropbacks of
        offences ahead, behind and tied before the half stopped the clock, and 85% of those
        down 1–8 in the fourth quarter (the engine's 60%, 61%, 60% and 62%). It holds in each
        pair of seasons: 90%, 86% and 87% of dropbacks in the last 15 seconds in 2021–22,
        2023–24 and 2025–26, and 74%, 68% and 62% with 16 to 30 left; with 31 to 60 left 61%,
        64% and 53%, where the engine is close. With a timeout left the last 15 seconds part
        less (66% against 56%), and earlier hardly at all.
      - **Where they throw.** In the last 15 seconds without a timeout real dropbacks went 20
        yards or more downfield on 20% (the engine's 10%) and at or behind the line on 5%
        (15%); they were sacked on 3% (6%) and scrambled on 2% (5%), and their throws went
        12.0 yards in the air (8.1). Deep throws grew from season to season (16%, 22% and 24%)
        and those behind the line fell (8%, 5% and 2.5%). With 16 to 30 seconds left they
        threw deep on 17% (13%) and behind the line on 8% (14%); with 31 to 60 as the engine
        did.
      - **Out of bounds.** Within each ending real plays stopped the clock more: in the last
        15 seconds without a timeout 89% of throws 1–19 yards downfield (the engine's 63%),
        89% of those at or behind the line (56%) and 73% of scrambles (47%); of the short
        throws 90%, 88% and 88% in each pair of seasons. The engine drew each from all of its
        situation's real plays of that look and ending, most of them from times when the clock
        didn't matter. Fourth-quarter offences tied or down 1–16 without a timeout in the last
        30 seconds completed 8% of their plays in bounds short of a first down (the engine's
        15%), ran in bounds on 4% (8.6%) and threw incomplete on 39% (32%).
      - **Spikes.** After a play that left the clock running with 10 to 20 seconds left, such
        an offence spiked as often as real ones after a first down (the engine 81%, real 83%),
        but after a play short of one it snapped again on a third (32% and 39% on second and
        third down; real 11% and 16%) and spiked on 39% and 32% (55% and 49%). Fewer plays
        short of a first down leave fewer of these, so the spikes are left as they are.
    - **The change.**
      - `models.urgent_state` marks an offence that needs the clock stopped: before the half
        at any score, and in the fourth quarter and overtime tied or down 1–8 without a field
        goal in hand; with no timeout left in the last 15 seconds, with 16 to 30 or with 31 to
        60, or with one or more in the last 15 (`URGENT`). Its seconds count whole, as the
        play-by-play's clock shows them.
      - Its dropbacks' endings take a shift of their own in each state
        (`GameModel.urgent_ending`), fitted over the late situation's own shifts on the 2,577
        real dropbacks in those states over 2021–26: with no timeout in the last 15 seconds
        +0.65 in log-odds for throws of 20 yards or more, −1.20 for those at or behind the
        line, −0.89 for sacks and −0.95 for scrambles, against throws of 1–19 yards.
      - Within the look and ending drawn, a dropback that would leave the clock running after
        a first down, or short of one (`models.CLOCK_CLASSES`), is kept with a weight of its
        own against one that stops it, and otherwise drawn again from the same look and
        ending, up to eight times (`GameModel.urgent_clock`, `models.CLOCK_TRIES`). The
        weights are fitted as the looks' shifts are, on the real dropbacks in each state
        against the plays they could have been drawn from: with no timeout in the last 15
        seconds −1.17 and −1.69 in log-odds (kept about a third and a fifth as often), with 16
        to 30 left −0.22 and −0.60, with 31 to 60 −0.01 and −0.39, and with a timeout or more
        in the last 15 seconds −0.12 and −0.41.
      - In those states the offence keeps the better of two plays only when both leave the
        clock alike; otherwise it keeps the first, as drawn.
      - Without a timeout, the pass-or-run model has a shift of its own for those states
        (`models.URGENT_PASS_STATE`, +0.72 in log-odds): such offences ran on 6% of their
        snaps, where the engine ran on 10%.
      - Models pickled before this step play as before.
    - **Results** (`teams`, four seeds each):

      | Over all 2021–26 games | Real | Step 15 | Step 16 |
      |------------------------|-----:|--------:|--------:|
      | Needing the clock stopped, no timeout, last 15 seconds: dropbacks that stopped it | 87.4% | 60.7% | 84.5% |
      | – with 16–30 seconds left | 68.2% | 56.4% | 66.0% |
      | – with 31–60 seconds left | 59.6% | 54.2% | 58.7% |
      | – runs, last 15 seconds | 8.2% | 13.5% | 7.6% |
      | – runs, 16–30 seconds left | 5.0% | 9.4% | 5.6% |
      | – dropbacks thrown 20 yards or more, last 15 seconds | 20.4% | 10.4% | 20.8% |
      | – thrown at or behind the line | 5.1% | 15.0% | 5.2% |
      | – air yards a throw | 12.0 | 8.1 | 12.0 |
      | – throws of 1–19 yards that stopped the clock | 88.9% | 63.0% | 85.4% |
      | With a timeout or more, last 15 seconds: dropbacks that stopped it | 66.0% | 56.0% | 63.0% |
      | Fourth quarter, tied or down 1–16, no timeout, last 30 seconds: plays that stopped the clock | 65.9% | 53.6% | 62.7% |
      | – completions in bounds short of a first down | 8.0% | 15.0% | 10.8% |
      | – runs in bounds | 3.8% | 8.6% | 6.7% |
      | – incomplete | 39.2% | 32.1% | 38.9% |
      | – intercepted | 6.3% | 3.6% | 5.2% |
      | Down 1–8, no timeout, the clock running with 10–20 seconds left: spiked | 84% | 52% | 64% |
      | Last drives that ran out: down 1–3 | 20.4% | 27.8% | 24.6% |
      | – down 4–8 | 20.4% | 34.0% | 28.4% |
      | – tied | 36.4% | 36.8% | 34.9% |
      | Down 1–3, last drives: a field goal tried | 40.3% | 26.2% | 28.7% |
      | Games that go to overtime | 6.2% | 5.1% | 5.3% |
      | Tying scores in the last 30 seconds, per 100 games | 3.4 | 2.3 | 2.45 |
      | Final margin of 1–3 points | 24.7% | 21.5% | 21.6% |
      | Led by 1–3 at 5:00: the trailer's points from then on | 3.57 | 3.41 | 3.31 |
      | Led by 4–8 at 5:00: the trailer's points from then on | 3.62 | 3.39 | 3.33 |
      | – the leader's | 2.24 | 2.46 | 2.45 |
      | – tied before the last play of regulation | 9.7% | 6.5% | 7.3% |
      | Within 8 points at 5:00 | 48.1% | 48.7% | 49.5% |
      | – at 2:00 | 50.7% | 48.5% | 48.4% |
      | – before the last play of regulation | 53.6% | 51.9% | 51.7% |
      | Margin given back from 5:00 to 2:00, a point of the margin at 5:00 | 0.041 ± 0.009 | 0.030 | 0.023 |

      Offences that need the clock stopped now play their last minute as real ones do, and
      their last drives run out less often, but still more often than real ones', and the
      trailers score no more from 5:00 on (each within noise of step 15). Down 1–3 the rest of
      the gap is mostly the kick: of the engine's last drives that run out, 15% end in
      field-goal range (real 2%), 7% with 3 seconds or more left at their last snap (real
      none), and it tries a field goal on 29% of its last drives (real 40%). Down 4–8, more of
      those that run out still end on a completion in bounds (38%; real 28%). With 10 to 20
      seconds left and the clock running, offences without a timeout spike more often, 64%
      (real 84%), as fewer of their plays end short of a first down in bounds; after one that
      does they still snap again on a third. What is left of the last 15 seconds is before the
      half: offences ahead or tied there stop the clock with 84% and 81% of their dropbacks
      (real 90% and 92%), where those behind and those down 1–8 in the fourth quarter match
      (86% and 84%; real 87% and 85%).
    - Elsewhere (`check` and the box scores in the tables at the top; the known gaps):
      - `check` AUCs (five seeds): games 0.58 to 0.645 (step 15 0.58 to 0.63; with the same
        seeds −0.003 on average, ± 0.016), drives 0.568 to 0.579 (0.567 to 0.577), plays 0.594
        to 0.606 (0.594 to 0.605). Its 2025–26 games score 45.0 points (step 15 45.0; the
        lines 44.8, real 46.0) and go to overtime 5.6% of the time (5.8%, real 5.8%), and the
        spreads of game totals and winning margins read 13.9 and 13.7 (13.8 and 13.65, real
        14.0 and 13.9).
      - Box scores (four map seeds): AUC 0.50 to 0.52 (over eight subsamples of each run
        0.520; step 15's 0.518). Points read 22.29 to 22.55 a team (step 15 22.07 to 22.48;
        the lines implied 22.4), with the offences' mean quality −0.12 to −0.14 (−0.11 to
        −0.13), and over all 2021–26 games 22.27 (`teams`, four seeds; step 15 22.44, the
        lines 22.30, real 22.57), within the map's own noise. Interceptions read 0.77 (0.75 to
        0.79; step 15 0.74, real 0.72): about 0.01 of that is the late deep throws, which are
        picked off as often as real ones (above). The rest moved within noise.
      - Habits (four seeds): the pass rates over expected in the last five minutes of the game
        are reproduced 0.40 (step 15 0.47; its seeds read 0.29 to 0.53, step 15's 0.39 to
        0.52) and in the last two minutes of the first half 0.58 (0.63), and third downs
        converted over expected 0.99 (0.92). The rest moved within noise.
      - Team by team, on 2025–26 replayed as `check` does (one seed): the teams stray 38 on
        average against a chance level of 30 (step 15 39 against 34).
      - Gaps 1 and 2 (five seeds): 122.0 rush and pass plays in regulation (step 15 121.8,
        real 120.4), 21.4 drives (21.4) and 7.6 punts (7.7); over all 2021–26 games 122.5
        (122.4, real 122.3). First-half drives from the offence's own 40 or worse with 0:45 to
        2:00 left run out less often: over all 2021–26 games 15% (17%, real 14%), scoring on
        30% (28%, real 33%). The first half's last snap comes a little later (over all 2021–26
        games with 7.1 seconds left; 7.7, real 9.5), and spikes are fewer (0.255 a game; 0.29,
        real 0.27). The rest of the end of each half moved within noise (the known gaps
        above).
      - Gap 3 (four seeds): the two teams' plays correlate −0.525 to −0.54
        (`tendencies.pair_stats`; step 15 −0.51 to −0.55, real −0.47 ± 0.02), their dropback
        shares −0.33 to −0.36 (−0.34 to −0.37, real −0.31 ± 0.02), first downs −0.18 to −0.22
        (−0.18 to −0.23; real −0.15 ± 0.03), yards per play +0.07 to +0.08 (+0.05 to +0.09;
        real +0.06 ± 0.03) and no-huddle use −0.03 to −0.08 (−0.04 to −0.07; real −0.03 ±
        0.03). The game's plays spread a little more (variance 59.8 to 63.5, 61.8 on average;
        step 15 61.1, real 69.6 ± 3.3), the late windows' part 20.1 to 21.7 (20.75 on average;
        step 15 20.05, real 22.7): their offences that need the clock stopped get more plays
        off.
      - The engine is about as fast: timed in turn four times each, step 15's code took 5.7 to
        8.4 seconds for 2,000 games and step 16's 5.8 to 8.1 (on average 6.8 and 6.9), and
        fitting 35 to 41 seconds and 38 to 43: the new shifts add about 3 seconds to the fit.
      - Tests: `models.urgent_state` marks the four states, and leaves out leaders in the
        fourth quarter, offences down 9 or more and those with a field goal in hand, and its
        seconds count whole; how each play leaves the clock; a dropback drawn again stays in
        its look, ending and window, and is drawn evenly among them; on a model fitted on the
        2025 season the new shifts give back each state's real mix of endings and of how
        dropbacks leave the clock to within 0.01, and in 3,000 simulated games 83% of the
        dropbacks by offences with no timeout in the last 15 seconds stop the clock, where the
        same model without them gives 55%. In `test_half_ends`, games where a tied offence's
        last play runs out the clock come about once in 400, so it plays 4,000.
    - **What's left.** Trailing offences' last drives still run out more often than real ones'
      (down 4–8, 28% against 20%; down 1–3, 25% against 20%), and games go to overtime less
      often (5.3% against 6.2%), with fewer tying scores in the last 30 seconds (2.45 per 100
      games against 3.4). Down 1–3, the engine tries a field goal on 29% of its last drives
      (real 40%), and 15% of those that run out end in field-goal range (real 2%). With 10 to
      20 seconds left and the clock running, offences without a timeout spike 64% of the time
      (real 84%), snapping a play instead after one short of a first down. The trailers from
      5:00 on still score less than real ones (down 4–8, 3.33 points against 3.62), the
      leaders up 4–8 more (2.45 against 2.24), and the games don't tighten (within 8 points
      49.5% and 48.4% of the time at 5:00 and 2:00; real 48% and 51%). The first half's last
      snap comes with 7.1 seconds left (real 9.5).

Phase 2 closed after step 16. Steps 1 to 4 played the habits the phase set out with (tempo,
pass rates by situation, fourth downs and two-point tries, and how teams line up). Steps 5 to
12 followed what those measured: each team's strength, and how its line shapes game plans,
pace and how plays end. Steps 13 to 16 took up the end of each half and of the game. A step 17
would have taken up trailing offences' last drives (the tying kick), which touch a play or two
a game; what it would have measured is in gap 2, unfixed.

### Phase 3: players (done)

What lineups need from Scrimmage is each player's DraftKings points: how widely they spread
around the player's average, how often they reach a ceiling, and how they move with teammates'
and opponents' points. Phase 4 sets each player's average from props and ETR's projections, so
this phase is about everything but the average.

Measured with `python -m scrimmage players` (step 1). It replays every 2021–26 regular-season
game with its line and each team's habits, as `teams` does, and with the players who played in
it, each given the share of the ball they had in the team's other games that season. Players
are compared by role, ranked by those shares: the quarterback, running backs 1 and 2, wide
receivers 1 to 3, the first tight end, and the defence. For each role, real against simulated:

- DraftKings points: mean, sd, and the 90th and 99th percentiles;
- the box-score lines behind them: targets, receptions, carries, yards and touchdowns;
- correlations of points between teammates (the quarterback with each receiver and back,
  receivers with each other, backs with their defence) and with opponents (the two
  quarterbacks, a quarterback with the other team's receivers, a back with the other defence);
- each role's share of the team's targets and designed carries in each situation (step 2), and
  of each result: a target caught or not and the yards after the catch, a carry's gain, and
  touchdowns by distance (step 4).

The phase has six steps, fixed now. A step is added only if the measure shows a miss that
clearly changes players' DraftKings points; anything else goes to the known gaps.

1. **Players on the ball, and the measure.** Done. The old engine's player layer is carried
   over (Players, under What the engine does now), crediting two-point conversions as well,
   and the measure is built. Its first run is the baseline for the later steps. Around their
   means, players' points spread about as real ones' do (sd over the mean within 0.08 of real
   for every role), and the quarterback moves with the team's receivers and backs, and with
   the other defence, as real ones do. Three things miss. Quarterbacks' points spread too
   narrowly (sd 7.8 against 8.5). Wide receivers move together too little, within a team (the
   first and second +0.02 against +0.08) and across the game (the two teams' first +0.02
   against +0.09). And first running backs, wide receivers and tight ends average 7–13% fewer
   points than real ones (second running backs 7% more): the layer has them leave games on top
   of shares that already include the games they left, and gives them plays no better than
   anyone's.
   - **The change.**
     - The engine calls `on_play` on each dropback and run with the play's own record: its
       event; whether it was complete, intercepted or fumbled away; whether it was thrown to a
       receiver (`target`, new in the event log: a pass with a receiver named); its air yards;
       and the yards a player is credited with (the real play's own yards, penalties after it
       left out, held to the field; to the goal line on a touchdown; to where a touchdown
       drawn from too far out was stopped short), with the situation (down, distance, field
       position, quarter, seconds left in the half and the score). This replaces the hook's
       old form, which Scrimmage never used and which took a Hail Mary's record from the wrong
       table. The engine also calls `on_try` on each successful two-point try. Games play as
       before.
     - `scrimmage/players.py` is the player layer (above): `Rosters` holds each game's players
       and their weights, `Box` takes the hooks and keeps each player's line, and `draftkings`
       and `defence_points` score them.
     - `scrimmage/roles.py` and `python -m scrimmage players` are the measure. The real side
       credits each player from the play-by-play as the layer does (two-point conversions
       included, kneel-downs left out): over 30,589 player-games of 2021–26 its DraftKings
       points are within half a point of those from the official weekly stats 99.2% of the
       time, with correlations of 0.9986 to 0.9998 by position. Each game's players are those
       who took an offensive snap in it (nflverse snap counts, matched to player IDs through
       `players.csv`; they hold 99.9% of the passes, targets and carries). A player's share in
       a game is what they had a game in the team's other games that season, with one game of
       their position's default added. The roles rank the players by those shares (the
       quarterback by dropbacks, running backs by touches, wide receivers and tight ends by
       targets), so they are known before the game, as on a slate.
   - **Results** (the 2021–26 regular-season games with a line, 3,104 team-games; the engine
     two seeds of two replays each; real / simulated):

     | DraftKings points | Mean | sd | sd over the mean | 90th percentile | 99th percentile |
     |-------------------|-----:|---:|-----------------:|----------------:|----------------:|
     | Quarterback | 17.30 / 17.27 | 8.51 / 7.83 | 0.49 / 0.45 | 28.6 / 27.8 | 39.6 / 38.9 |
     | Running back 1 | 14.71 / 13.14 | 9.06 / 8.42 | 0.62 / 0.64 | 27.2 / 24.6 | 41.2 / 38.9 |
     | Running back 2 | 6.20 / 6.66 | 6.09 / 6.00 | 0.98 / 0.90 | 14.3 / 14.7 | 27.2 / 26.8 |
     | Wide receiver 1 | 14.55 / 13.08 | 9.50 / 8.93 | 0.65 / 0.68 | 28.0 / 25.9 | 42.5 / 39.3 |
     | Wide receiver 2 | 9.50 / 8.72 | 7.71 / 7.13 | 0.81 / 0.82 | 20.0 / 18.4 | 34.3 / 32.6 |
     | Wide receiver 3 | 5.76 / 5.35 | 6.01 / 5.40 | 1.04 / 1.01 | 13.9 / 12.7 | 26.4 / 24.2 |
     | Tight end 1 | 8.68 / 7.54 | 7.02 / 6.53 | 0.81 / 0.87 | 17.9 / 16.2 | 30.6 / 29.8 |
     | Defence | 6.33 / 6.32 | 5.61 / 5.36 | 0.89 / 0.85 | 14.0 / 13.5 | 22.0 / 21.5 |

     | A game | Real | Simulated |
     |--------|-----:|----------:|
     | Quarterback: passing yards (sd) | 224 (81) | 226 (67) |
     | – passing touchdowns | 1.41 | 1.42 |
     | – interceptions | 0.70 | 0.77 |
     | – carries, scrambles included | 3.13 | 3.35 |
     | – rushing yards | 17.7 | 19.3 |
     | Running back 1: carries | 14.3 | 13.3 |
     | – rushing yards | 62.3 | 55.6 |
     | – targets | 3.29 | 3.03 |
     | – receiving yards | 19.1 | 15.9 |
     | Wide receiver 1: targets | 7.73 | 7.35 |
     | – receiving yards | 64.2 | 57.8 |
     | – receiving touchdowns | 0.385 | 0.350 |
     | Tight end 1: targets | 4.84 | 4.57 |
     | – receiving yards | 36.2 | 31.7 |
     | – receiving touchdowns | 0.248 | 0.197 |

     | Correlation of DraftKings points | Real (± sd) | Simulated |
     |----------------------------------|------------:|----------:|
     | Quarterback with running back 1 | +0.110 ± 0.016 | +0.120 |
     | – with wide receiver 1 | +0.376 ± 0.016 | +0.385 |
     | – with wide receiver 2 | +0.357 ± 0.018 | +0.350 |
     | – with wide receiver 3 | +0.228 ± 0.017 | +0.263 |
     | – with tight end 1 | +0.287 ± 0.017 | +0.278 |
     | – with the defence | −0.061 ± 0.021 | −0.049 |
     | Running back 1 with running back 2 | −0.107 ± 0.017 | −0.120 |
     | – with wide receiver 1 | +0.017 ± 0.016 | +0.021 |
     | – with tight end 1 | −0.012 ± 0.017 | −0.015 |
     | – with the defence | +0.065 ± 0.017 | +0.081 |
     | Wide receiver 1 with wide receiver 2 | +0.080 ± 0.019 | +0.021 |
     | – with wide receiver 3 | −0.038 ± 0.017 | −0.018 |
     | – with tight end 1 | −0.019 ± 0.017 | −0.028 |
     | – with the defence | −0.015 ± 0.019 | −0.059 |
     | Wide receiver 2 with wide receiver 3 | +0.001 ± 0.017 | +0.041 |
     | Quarterback with the other team's quarterback | +0.179 ± 0.028 | +0.153 |
     | – with their running back 1 | +0.048 ± 0.019 | +0.001 |
     | – with their wide receiver 1 | +0.088 ± 0.021 | +0.071 |
     | – with their tight end 1 | +0.068 ± 0.017 | +0.051 |
     | – with their defence | −0.436 ± 0.014 | −0.460 |
     | Running back 1 with the other team's running back 1 | −0.066 ± 0.024 | −0.091 |
     | – with their wide receiver 1 | −0.010 ± 0.018 | +0.017 |
     | – with their defence | −0.293 ± 0.015 | −0.290 |
     | Wide receiver 1 with the other team's wide receiver 1 | +0.091 ± 0.028 | +0.023 |
     | – with their defence | −0.202 ± 0.017 | −0.158 |
     | Defence with the other team's defence | −0.212 ± 0.020 | −0.184 |

     The real sd is a bootstrap over games. The simulated figures average the two seeds, which
     differ by 0.017 on average (at most 0.054: the second and third wide receivers, +0.014
     and +0.068).
   - **Where the misses come from.**
     - **The quarterback's spread.** On 6.5% of real team-games two quarterbacks threw 5
       passes or more. The layer has one quarterback throw every pass, so the role's passing
       yards spread as the team's do (sd 67 a game), where real quarterbacks' spread wider
       than their teams' (81 against 72.5). In games with one quarterback on each side real
       quarterbacks' points have an sd of 8.27 (all games 8.51; the engine 7.83): leaving
       games is about a third of the gap in variance (step 5). The rest is the team's passing:
       real teams' attempts spread more from game to game (sd 8.1 against 7.3), and so do
       their yards a pass (1.88 against 1.82). In 2025, replayed as in `teams` with the model
       fitted on 2024–25, a team's yards a pass swung from game to game, beyond what chance
       gives, with an sd of 0.96 yards in real games and 0.84 in the engine's.
     - **Receivers together.** A good day for a team's passing lifts all its receivers, and in
       real games the other team's too. The engine's passes share less of their fortune within
       a game (above), and its two teams' plays move together less than real ones' (gap 3). So
       its first and second wide receivers correlate +0.02 (real +0.08), the two teams' first
       wide receivers +0.02 (+0.09), and a quarterback with the other team's first running
       back 0.00 (+0.05). In games with one quarterback on each side the real figures read
       +0.07, +0.10 and +0.07. And with each player's share the same in every game, the third
       wide receiver follows the quarterback more closely than a real one does (+0.26 against
       +0.23): a real third receiver's share swings from game to game (step 3).
     - **The defences.** A first wide receiver's points go against their own defence's in the
       engine (−0.06, real −0.02), and with the other defence's less than real ones' (−0.16
       against −0.20).
     - **The means.** Replayed without the layer's exits (2024–25, one seed of two replays),
       the regulars get the targets and carries real ones did: first wide receivers 7.54
       targets against 7.51, tight ends 4.87 against 4.90, first running backs 14.2 carries
       against 14.3 and 3.19 targets against 3.20 (second wide receivers 5.11 against 5.32).
       The exits take some of the regulars' points (first running backs 6.1%, second wide
       receivers 5.8%, first wide receivers 4.6%, tight ends 2.5%): each player's share comes
       from the team's other games, which already include the games they left early, and the
       layer has them leave at the old engine's rates on top. The rest is what they do with
       the ball. A first wide receiver's target is worth 7.9 yards against 8.3 real, a tight
       end's 6.9 against 7.5 (touchdowns on 4.3% of targets against 5.1%), and a first running
       back's carry 4.18 yards against 4.36 and target 5.2 against 5.8; the second and third
       wide receivers' are as real ones'. The engine gives a player the yards of the real play
       it draws for the team, and the regulars do more with the ball than the players behind
       them (step 4).
   - **Speed and tests.**
     - The engine is as fast with the layer: timed in turn four times each, 2,000 games took
       5.8 to 7.1 seconds with it and 6.2 to 6.8 without (on average 6.4 and 6.5). The measure
       takes about 4 minutes, fitting 48 seconds of it.
     - `tests/test_players.py`: rosters put the passer first and the players by weight;
       players are picked by their weights at each depth; each play is credited to its
       players, a catch and fumble to the receiver; a player who leaves hands on to the one
       below the starters; two-point tries go to the passer and a receiver or to a runner;
       DraftKings points, the defence's included; on a model fitted on 2025, simulated
       players' lines add up to the team's; real lines and shares from the play-by-play; each
       game gets a player's share from their other games; the roles follow the shares; and
       games play the same with the layer as without it. The engine's tests pass as before.
   - **What's left.** Quarterbacks don't leave games, and the other players leave on top of
     shares that already include it (step 5). Each game's shares don't swing, and a team's
     passes share too little of their fortune within a game (step 3): the first and second
     wide receivers move together too little, and the third follows the quarterback too
     closely. The regulars' plays are worth no more than anyone's (step 4). A first wide
     receiver's points go against their own defence's too much (step 6). Across the game the
     two teams' receivers move together too little (+0.02 against +0.09), with the game's
     plays (gap 3); it matters to stacks that take a player from the other team, so if steps 2
     to 6 leave it, it is the case for a step of its own. The means are left to phase 4.
2. **Shares by situation.** Done. Who gets the ball changes with the situation. A first
   running back gets 33% of a team's throws 3 yards or more behind the line and about 1% of
   those 10 yards or more downfield; the quarterback 23% of the designed carries on a third or
   fourth down with 1 to 3 to go; the first tight end 28% of the targets in 13 personnel; and
   in the fourth quarter of a game 17 or more points apart the second running back gets as
   many carries as the first. What lasts from one half of a season to the other is the role's
   share in each situation, and a player's own beyond it only by depth. The layer now draws
   each target and designed carry by the player's share times lifts for the play's situation
   (Players, under What the engine does now). The roles' shares in each situation follow real
   ones, and the regulars' points move toward real: first running backs, wide receivers and
   tight ends gain 1–4% in mean (second running backs lose 2%, toward real), and the wide
   receivers' and tight ends' points spread wider, toward real. First running backs' receiving
   touchdowns now fall short (0.075 a game against 0.109): real ones score on more of their
   targets than others do in the same situation (step 4).
   - **What lasts.** Each player's lifts were fitted on one half of each 2021–26 season and
     scored on the other half's plays, by the log loss of who got each target (98,462 of them)
     and designed carry (75,508). A lift is how much more or less of the ball a player gets at
     a level of a situation (a band of depth, say) than their share gives them, the situations
     fitted together. A role's lift is that of all the players in the role over the six
     seasons (below the roles, by position: other quarterbacks, backs, receivers and tight
     ends); a player's own is shrunk toward their role's by a pseudo-count of the targets or
     carries their share gives them there.

     | Who gets the ball, picked by | Targets: other half | Each game | Carries: other half | Each game |
     |------------------------------|--------------------:|----------:|--------------------:|----------:|
     | Their share alone | 2.0829 | 2.0829 | 1.1193 | 1.1193 |
     | Their own lifts in every situation | 1.9428 | 1.9539 | 1.0958 | 1.1045 |
     | – shrunk four times as hard | 1.9313 | 1.9265 | 1.0842 | 1.0784 |
     | Their role's lifts | 1.9215 | 1.9170 | 1.0699 | 1.0652 |
     | Their role's, and by depth their own (played) | 1.9178 | 1.9038 | 1.0699 | 1.0652 |

     In the columns for each game, a game's lifts leave out its own plays, as the measure
     plays them: a role's come from all the other games, a player's own from the team's other
     games that season. A player's own lifts beyond their role's last only by depth: a deep
     threat, a slot receiver, a back who catches screens. Added in any other situation, at
     every pseudo-count tried, they predict the other half worse, for targets and carries
     alike; even a quarterback's own share of the carries at the goal line or on short downs
     gains less on the quarterbacks' carries than it loses on the rest. By depth a player's
     own lift (pseudo-count 10) predicts the other half 0.0037 a target better than the
     role's, and each game 0.0132 better.
   - **The roles' shares in each situation** (the measure below; real / simulated):

     | Share of the team's targets | Real | Simulated |
     |-----------------------------|-----:|----------:|
     | All: running back 1 / wide receiver 1 / tight end 1 | 0.104 / 0.243 / 0.152 | 0.096 / 0.235 / 0.148 |
     | 3 or more yards behind the line: running back 1 | 0.328 | 0.301 |
     | 1–2 yards: tight end 1 | 0.181 | 0.176 |
     | 25 yards or more: wide receivers 1 / 2 / 3 | 0.331 / 0.267 / 0.163 | 0.321 / 0.248 / 0.153 |
     | – tight end 1 | 0.063 | 0.066 |
     | Inside the 5: wide receiver 1 / tight end 1 / running back 1 | 0.245 / 0.185 / 0.067 | 0.233 / 0.176 / 0.064 |
     | 12 personnel: wide receiver 3 | 0.060 | 0.060 |
     | 13 personnel: tight end 1 / wide receiver 3 | 0.280 / 0.025 | 0.263 / 0.025 |
     | Fourth quarter, 17 or more apart: wide receiver 1 | 0.194 | 0.181 |

     | Share of the team's designed carries: running back 1 / 2 / quarterback | Real | Simulated |
     |------------------------------------------------------------------------|-----:|----------:|
     | All | 0.587 / 0.243 / 0.058 | 0.563 / 0.257 / 0.057 |
     | Inside the 5 | 0.578 / 0.201 / 0.131 | 0.551 / 0.222 / 0.129 |
     | Third or fourth down, 1–3 to go | 0.421 / 0.203 / 0.227 | 0.424 / 0.224 / 0.208 |
     | Last 2 minutes of a half | 0.557 / 0.231 / 0.109 | 0.532 / 0.245 / 0.098 |
     | Fourth quarter, 17 or more apart | 0.329 / 0.333 / 0.032 | 0.359 / 0.352 / 0.036 |

     Across each situation's levels the engine's shares move as real ones do. Of how far a
     role's share at a level sits from its share over all of them, the engine misses by 8%
     (depth) to 24% (the state of the game, personnel) of the real distance for targets, and
     by 8% to 18% for carries. The regulars' shares sit a little under real ones in most
     situations, as they do over all: the layer has them leave games on top of shares that
     already include the games they left (step 5). On the real plays, the lifts hand each role
     about its real share: first running backs 3.21 targets a game against 3.29 and 14.30
     carries against 14.29, first wide receivers 7.82 targets against 7.72, first tight ends
     4.85 against 4.84.
   - **The change.**
     - The engine's `on_play` record also carries the play's shotgun (0 or 1) and personnel
       group (an index in `models.PERSONNEL`), as replayed. Games play as before.
     - `players.SITUATIONS` names the situations' levels, and `players.situation` places plays
       in them, the engine's or real ones. `Rosters` holds each player's targets and designed
       carries a game and their lifts at every level; `Box` draws each target and designed
       carry by share times lifts at the play's levels, and with `track` counts each player's
       targets and carries at each level. A two-point try draws its receiver or runner as at
       the goal line on a short third down.
     - `roles.situational_lifts` fits the lifts: each situation in turn against the others,
       over three rounds. A role's lift at a level is the targets (or carries) its players got
       there over what the rest of the model gives them, over all the teams and seasons; by
       depth each player has their own, (H + 10 m) / (E + 10) from the team's other games that
       season, with H and E their own and m their role's (`roles.KAPPA`). Each game's lifts
       are counted without that game's plays. The roles rank running backs by targets and
       carries a game, wide receivers and tight ends by targets, as before; five of the 21,722
       real role slots now break a tie the other way, so a few real figures differ from step
       1's by 0.01. `roles.situation_counts` and `roles.situation_table` give the shares by
       situation, which `python -m scrimmage players` now prints.
   - **Results** (as at step 1; real / step 1 / step 2):

     | DraftKings points | Mean | sd | 90th percentile | 99th percentile |
     |-------------------|-----:|---:|----------------:|----------------:|
     | Quarterback | 17.30 / 17.27 / 17.23 | 8.51 / 7.83 / 7.81 | 28.6 / 27.8 / 27.7 | 39.6 / 38.9 / 39.0 |
     | Running back 1 | 14.71 / 13.14 / 13.33 | 9.06 / 8.42 / 8.38 | 27.2 / 24.6 / 24.9 | 41.2 / 38.9 / 38.8 |
     | Running back 2 | 6.20 / 6.66 / 6.52 | 6.09 / 6.00 / 5.84 | 14.3 / 14.7 / 14.3 | 27.2 / 26.8 / 25.9 |
     | Wide receiver 1 | 14.54 / 13.08 / 13.21 | 9.50 / 8.93 / 9.04 | 27.9 / 25.9 / 26.2 | 42.5 / 39.3 / 39.9 |
     | Wide receiver 2 | 9.51 / 8.72 / 8.98 | 7.72 / 7.13 / 7.34 | 20.0 / 18.4 / 18.9 | 34.3 / 32.6 / 33.0 |
     | Wide receiver 3 | 5.76 / 5.35 / 5.45 | 6.00 / 5.40 / 5.52 | 13.9 / 12.7 / 12.9 | 26.4 / 24.2 / 25.0 |
     | Tight end 1 | 8.68 / 7.54 / 7.83 | 7.02 / 6.53 / 6.61 | 17.9 / 16.2 / 16.6 | 30.6 / 29.8 / 29.6 |
     | Defence | 6.33 / 6.32 / 6.32 | 5.61 / 5.36 / 5.36 | 14.0 / 13.5 / 13.5 | 22.0 / 21.5 / 21.5 |

     | A game | Real | Step 1 | Step 2 |
     |--------|-----:|-------:|-------:|
     | Quarterback: carries, scrambles included | 3.13 | 3.35 | 3.23 |
     | – rushing yards | 17.7 | 19.3 | 18.5 |
     | – rushing touchdowns | 0.183 | 0.162 | 0.171 |
     | Running back 1: carries | 14.3 | 13.3 | 13.8 |
     | – rushing yards | 62.3 | 55.6 | 58.0 |
     | – rushing touchdowns | 0.478 | 0.451 | 0.472 |
     | – targets | 3.29 | 3.03 | 3.03 |
     | – receiving touchdowns | 0.109 | 0.118 | 0.075 |
     | Running back 2: carries | 5.93 | 6.36 | 6.34 |
     | – receiving touchdowns | 0.045 | 0.064 | 0.042 |
     | Wide receiver 1: targets | 7.72 | 7.35 | 7.38 |
     | – receiving yards | 64.2 | 57.8 | 58.2 |
     | – receiving touchdowns | 0.385 | 0.350 | 0.363 |
     | Wide receiver 2: targets | 5.32 | 4.89 | 5.07 |
     | – receiving yards | 42.6 | 39.3 | 40.4 |
     | Tight end 1: targets | 4.84 | 4.57 | 4.66 |
     | – receiving yards | 36.2 | 31.7 | 32.4 |
     | – receiving touchdowns | 0.248 | 0.197 | 0.220 |

     | Correlation of DraftKings points | Real (± sd) | Step 1 | Step 2 |
     |----------------------------------|------------:|-------:|-------:|
     | Quarterback with running back 1 | +0.110 ± 0.016 | +0.120 | +0.085 |
     | – with wide receiver 1 | +0.376 ± 0.016 | +0.385 | +0.397 |
     | – with tight end 1 | +0.287 ± 0.017 | +0.278 | +0.290 |
     | Running back 1 with running back 2 | −0.107 ± 0.017 | −0.120 | −0.135 |
     | – with wide receiver 1 | +0.016 ± 0.016 | +0.021 | +0.009 |
     | Wide receiver 1 with wide receiver 2 | +0.079 ± 0.019 | +0.021 | +0.023 |
     | – with the defence | −0.015 ± 0.019 | −0.059 | −0.044 |
     | Wide receiver 2 with wide receiver 3 | 0.000 ± 0.017 | +0.041 | +0.014 |
     | Quarterback with the other team's running back 1 | +0.048 ± 0.019 | +0.001 | −0.002 |
     | – with their tight end 1 | +0.068 ± 0.017 | +0.051 | +0.039 |
     | Running back 1 with the other team's wide receiver 1 | −0.010 ± 0.018 | +0.017 | +0.006 |
     | Wide receiver 1 with the other team's wide receiver 1 | +0.090 ± 0.028 | +0.023 | +0.033 |
     | – with their defence | −0.201 ± 0.017 | −0.158 | −0.164 |

     These are the correlations that moved by 0.01 or more, and the four that miss real by
     more than 2 sd (seven at step 1): the first and second wide receivers, a quarterback with
     the other team's first running back, the two teams' first wide receivers, and a first
     wide receiver with the other defence. The other 13 of the 26 moved by less than 0.01. The
     simulated figures average the two seeds, which differ by 0.022 on average (at most 0.050:
     the two quarterbacks, +0.188 and +0.138).
   - **Where the misses come from.**
     - **First running backs' receiving touchdowns.** On the real targets of 2021–26 the lifts
       would hand first running backs 0.084 receiving touchdowns a game against the 0.109 they
       scored (by their shares alone, 0.148). Inside the 5 they get what they scored (0.030
       against 0.031); outside it real backs score on more of their targets than their share
       there gives them (0.077 against 0.054), about half of it on throws 10 yards or more
       downfield, which real backs turn into touchdowns 2.5 times as often. The same holds for
       quarterbacks' designed carries: real ones score 0.119 touchdowns a game on them, and
       the lifts would hand them 0.089 (with the goal line split finer, at the 2 or at the 1,
       0.092 to 0.093, and the log loss moves by less than 0.0005). The layer draws the player
       by the play's situation alone, whatever the play's outcome; the engine knows the
       outcome first, so step 4 can draw by it too.
     - **The quarterback with the first running back.** +0.085 against +0.110 (step 1 +0.120).
       With the first running back's receiving touchdowns, which count for both, taken out of
       both players' points: real +0.047, step 1 +0.048, step 2 +0.036. About two-thirds of
       the fall goes with those touchdowns.
     - **Second running backs' spread.** Their points spread less than at step 1 (sd 5.84
       against 6.09; step 1 6.00), with fewer receiving touchdowns, now as many as real ones'
       (0.042 against 0.045; step 1 0.064).
   - **Speed and tests.**
     - The layer now weighs each pick by the play's situation, and the engine is about 7%
       slower with it: timed in turn four times each, 2,000 games took 5.1 to 5.6 seconds with
       it (5.40 on average) and 4.8 to 5.3 without (5.04). The lifts take about 2 seconds to
       fit, and the measure about 3 minutes.
     - `tests/test_players.py`, as at step 1 and also: a play's level in each situation; the
       lift columns; weights multiply the lifts at a play's known levels; targets and carries
       follow the lifts, and are counted at their levels; two-point tries are drawn as at the
       goal line on a short third down; on a model fitted on 2025, every simulated target is
       counted in a field zone and a down, and most at a depth, a personnel group and a
       formation; fitted lifts find planted patterns (a deep threat on one team and not the
       other, backs at the goal line, quarterbacks on short third downs); a role's lift is the
       same for every player in the role; changing who got the ball in one game leaves that
       game's lifts as they were; and the real counts by situation. The engine's tests pass as
       before.
   - **What's left.** Each game's shares don't swing (step 3). What players do with the ball
     (step 4): the regulars' yards a target, and the touchdowns real first running backs score
     on their targets and real quarterbacks on their carries beyond what their shares in the
     situation give them. Players leave games on top of shares that already include it, and
     the quarterback who throws doesn't change with the game: real teams' other quarterbacks
     throw 3% of dropbacks in normal play and 20% in the fourth quarter of a game 17 or more
     apart (step 5). The rest is as at step 1.
3. **Each game's shares.** Done. A player's share of the ball swings from game to game by more
   than chance. In team-games with their usual players, a first wide receiver's targets spread
   around what their share gives them with an sd of 2.75 a game where chance alone gives 2.35,
   and a first running back's carries 3.81 where it gives 2.33. The old engine's exits made
   some of that spread, in the wrong shape and on top of shares that already include the games
   players left, so they also took the regulars' means. The layer now draws each game's swings
   instead (Players, under What the engine does now): for the whole game each player's targets
   and designed carries are multiplied by draws sized by role, a back's two draws go together
   and so do the first two wide receivers' targets, and through the shares when one player
   gets more of the ball the others get less. The regulars get about as much of the ball as
   real ones (first wide receivers 7.71 targets a game against 7.72, first tight ends 4.89
   against 4.84), and their points move toward real: first running backs, wide receivers and
   tight ends gain 5–6% in mean and spread wider, their 90th percentiles now 0.4 to 1.0 points
   short of real ones' (step 2 1.3 to 2.3), and second running backs lose 4%, to real. A first
   wide receiver's points now follow the quarterback's a little too closely (+0.414 against
   +0.376), and the first and second wide receivers still move together too little (+0.018
   against +0.079), with the team's passing (gap 6).
   - **How far shares swing.** Each real player-game of 2021–26 was set against what the
     shares give on the team's own plays that game, each target and designed carry drawn among
     its players by their share times their role's lifts in the play's situation (step 2).
     Were the shares all there is, a player's count would spread around that by chance alone.
     Real counts spread more. The layer was replayed on the same plays, as at step 2 (with the
     old engine's exits) and as now, and each role's sd around what the shares give compared,
     in team-games with their usual players (below), the roles ranked as the measure ranks
     them:

     | sd of a game's count around what the shares give | Chance | Step 2 | Step 3 | Real |
     |--------------------------------------------------|-------:|-------:|-------:|-----:|
     | Wide receiver 1: targets | 2.35 | 2.74 | 2.76 | 2.75 |
     | Wide receiver 2 | 2.07 | 2.30 | 2.58 | 2.57 |
     | Wide receiver 3 | 1.72 | 1.90 | 2.19 | 2.21 |
     | Other wide receivers | 1.11 | 1.96 | 1.48 | 1.47 |
     | Tight end 1 | 2.00 | 2.14 | 2.29 | 2.29 |
     | Other tight ends | 0.98 | 1.25 | 1.16 | 1.16 |
     | Running back 1 | 1.53 | 1.65 | 1.94 | 1.94 |
     | Running back 2 | 1.22 | 1.38 | 1.48 | 1.48 |
     | Other running backs | 0.83 | 0.94 | 1.02 | 1.03 |
     | Running back 1: designed carries | 2.33 | 3.77 | 3.77 | 3.81 |
     | Running back 2 | 2.06 | 3.25 | 3.45 | 3.48 |
     | Other running backs | 1.12 | 2.00 | 1.98 | 2.00 |
     | Quarterback | 1.02 | 1.03 | 1.20 | 1.22 |

     The sizes (`players.SWING`, the sd of the log of a game's draw) were fitted so that each
     role's spread around its shares matches real ones': 0.24 for first wide receivers'
     targets, 0.35 and 0.40 for the second and third and 0.60 for the others; 0.23 and 0.46
     for tight ends; 0.46, 0.49 and 0.64 for the backs' targets and 0.40, 0.53 and 0.91 for
     their carries; and 0.34 for the quarterback's carries. A first wide receiver's targets
     swing least, by about a quarter either way, and those of the players below the regulars
     most. The quarterback's targets and the receivers' and tight ends' carries are too few to
     size, and don't swing. Each draw is divided by what it adds to the player's share on
     average, so shares hold over games: replayed on the real plays, each role gets within
     0.05 of a target or carry a game of what its shares give.
   - **The old exits.** Step 2's layer had running backs, wide receivers and tight ends leave
     13%, 11% and 9% of games, as the old engine did. That made nearly all of first wide
     receivers' and first running backs' carries' spread beyond chance (97% of it, in
     variance), a quarter to a half of the other regulars' targets', none of the quarterback's
     carries', and too much of the players' below the regulars (the other wide receivers 1.96
     against 1.47). It made the wrong shape: in games where their shares give them 2 targets
     or more, first wide receivers got under 40% of that in 6.8% of games (real 4.0%, step 3
     4.3%) and over 160% in 3.8% (real 6.5%, step 3 6.2%), and first running backs got over
     160% of their carries in 0.3% (real 2.3%, step 3 1.5%). And since a share comes from the
     team's other games, which already include the games the player left, the exits took the
     regulars' means: replayed on the real plays, first wide receivers got 0.21 targets a game
     fewer than real ones, second wide receivers 0.25 and first tight ends 0.18 fewer, and
     first running backs 0.63 carries fewer; with the exits off, each is within 0.12 of real.
     Swings fitted on top of the exits left the means short and teammates' counts further from
     going together as real ones do, so the exits are off; step 5 measures how often real
     players leave.
   - **Games missing a regular.** In 20.5% of real team-games the players' shares add up to
     under 85% of the team's targets a game that season: a regular missed the game. The shares
     hand the absent player's targets to all the others in proportion, but real teams give
     most of them to whoever takes the regular's place: in those games first wide receivers
     got 0.60 targets a game fewer than their shares give and first tight ends 0.33 fewer,
     third wide receivers 0.43 more and the receivers below them 0.32 more. The bigger shares
     fall shortest: there a first wide receiver whose share gives them a target a game more
     than another's gets 0.69 more, against 0.94 more in team-games whose shares add up to
     within 5% of the team's. So the swings were sized in team-games with their usual players,
     whose shares add up to within 10% of the team's targets or designed carries a game (62.5%
     of the player-games for targets, 54.5% for carries), and who takes over when a regular
     misses a game is left to step 5.
   - **How teammates go together.** With each player's swing drawn on its own, teammates'
     counts around their shares already go against each other about as real ones' do, through
     the shares: when one gets more of the ball the others get less. Two links were added,
     fitted with the sizes. A back's carries swing with their targets (a correlation of 0.38
     for first running backs, 0.70 for second and 0.27 for the others; `players.SWING_BACK`),
     as real backs' targets and carries go together beyond their shares. And the second wide
     receiver's targets swing with the first's (0.36; `players.SWING_WR`): real first and
     second wide receivers go against each other less than the shares alone would have them.
     In team-games with their usual players (step 2 with its exits; swings drawn on their own,
     without the links):

     | Correlation around what the shares give | Real | Step 2 | Own swings | Step 3 |
     |-----------------------------------------|-----:|-------:|-----------:|-------:|
     | Targets: wide receivers 1 and 2 | −0.227 | −0.207 | −0.289 | −0.223 |
     | – wide receivers 1 and 3 | −0.247 | −0.182 | −0.217 | −0.239 |
     | – wide receivers 2 and 3 | −0.211 | −0.148 | −0.205 | −0.229 |
     | – wide receiver 1 and tight end 1 | −0.256 | −0.172 | −0.214 | −0.228 |
     | – wide receiver 2 and tight end 1 | −0.177 | −0.152 | −0.176 | −0.208 |
     | – running backs 1 and 2 | −0.179 | −0.261 | −0.207 | −0.187 |
     | – running back 1 and wide receiver 1 | −0.150 | −0.105 | −0.125 | −0.150 |
     | – running back 1 and wide receiver 3 | −0.034 | −0.071 | −0.096 | −0.089 |
     | Designed carries: running backs 1 and 2 | −0.752 | −0.768 | −0.762 | −0.767 |
     | – quarterback and running back 1 | −0.165 | −0.169 | −0.193 | −0.212 |
     | A back's targets with their carries: running back 1 | +0.136 | +0.268 | −0.021 | +0.134 |
     | – running back 2 | +0.231 | +0.269 | +0.005 | +0.235 |
     | – other running backs | +0.084 | +0.243 | −0.004 | +0.080 |

     Over the 15 pairs of the regulars' targets the squared misses add to 0.006 (own swings
     0.015, step 2 0.03). An exit took both of a back's targets and carries, so the exits had
     them go together too much.
   - **The change.**
     - `players.SWING` holds each role's size for targets and for designed carries, and
       `SWING_BACK` and `SWING_WR` the links. `swing_classes` places each side's players in
       the roles (the quarterback who throws and the other quarterbacks; running backs by
       targets and carries a game; wide receivers and tight ends by targets; anyone else), and
       `draw_swings` draws each game's factors, each divided by what it adds to the player's
       share on average, to second order: less as it also grows the side's total, more as the
       others' factors shrink it. `Box` draws them when it is made (`swing={}` for none) and
       weighs each pick by them, so a game's swings hold through all its plays.
     - `players.EXIT_RATE` is now empty: players leave games only when given rates
       (`exit_rate`), and hand on as before.
     - The sizes and links were fitted by replaying every real 2021–26 dropback and designed
       run through `Box` sixteen times a round, nine rounds, each size moved by the slope of
       its role's variance around the shares and each link by its correlation's miss, and the
       last four rounds averaged.
   - **Results** (as at step 1; real / step 2 / step 3):

     | DraftKings points | Mean | sd | 90th percentile | 99th percentile |
     |-------------------|-----:|---:|----------------:|----------------:|
     | Quarterback | 17.30 / 17.23 / 17.18 | 8.51 / 7.81 / 7.83 | 28.6 / 27.7 / 27.8 | 39.6 / 39.0 / 39.0 |
     | Running back 1 | 14.71 / 13.33 / 14.10 | 9.06 / 8.38 / 8.78 | 27.2 / 24.9 / 26.2 | 41.2 / 38.8 / 41.0 |
     | Running back 2 | 6.20 / 6.52 / 6.23 | 6.09 / 5.84 / 5.89 | 14.3 / 14.3 / 14.2 | 27.2 / 25.9 / 26.6 |
     | Wide receiver 1 | 14.54 / 13.21 / 13.85 | 9.50 / 9.04 / 9.27 | 27.9 / 26.2 / 27.0 | 42.5 / 39.9 / 41.9 |
     | Wide receiver 2 | 9.51 / 8.98 / 9.32 | 7.72 / 7.34 / 7.65 | 20.0 / 18.9 / 19.8 | 34.3 / 33.0 / 34.6 |
     | Wide receiver 3 | 5.76 / 5.45 / 5.67 | 6.00 / 5.52 / 5.87 | 13.9 / 12.9 / 13.6 | 26.4 / 25.0 / 26.0 |
     | Tight end 1 | 8.68 / 7.83 / 8.29 | 7.02 / 6.61 / 7.02 | 17.9 / 16.6 / 17.5 | 30.6 / 29.6 / 32.5 |
     | Defence | 6.33 / 6.32 / 6.32 | 5.61 / 5.36 / 5.36 | 14.0 / 13.5 / 13.5 | 22.0 / 21.5 / 21.5 |

     | A game (sd) | Real | Step 2 | Step 3 |
     |-------------|-----:|-------:|-------:|
     | Quarterback: carries, scrambles included | 3.13 (2.85) | 3.23 (2.54) | 3.19 (2.58) |
     | Running back 1: carries | 14.3 (6.1) | 13.8 (6.0) | 14.5 (6.3) |
     | – rushing yards | 62.3 | 58.0 | 61.0 |
     | – rushing touchdowns | 0.478 | 0.472 | 0.503 |
     | – targets | 3.29 (2.46) | 3.03 (2.27) | 3.17 (2.57) |
     | – receiving yards | 19.1 | 15.8 | 16.6 |
     | Running back 2: carries | 5.93 (4.79) | 6.34 (4.44) | 6.07 (4.61) |
     | – targets | 1.79 (1.86) | 1.78 (1.78) | 1.73 (1.88) |
     | Wide receiver 1: targets | 7.72 (3.52) | 7.38 (3.58) | 7.71 (3.66) |
     | – receiving yards | 64.2 | 58.2 | 60.6 |
     | – receiving touchdowns | 0.385 | 0.363 | 0.393 |
     | Wide receiver 2: targets | 5.32 (3.06) | 5.07 (2.91) | 5.27 (3.13) |
     | – receiving yards | 42.6 | 40.4 | 41.7 |
     | Wide receiver 3: targets | 3.32 (2.53) | 3.12 (2.23) | 3.27 (2.53) |
     | Tight end 1: targets | 4.84 (2.99) | 4.66 (2.96) | 4.89 (3.18) |
     | – receiving yards | 36.2 | 32.4 | 34.3 |
     | – receiving touchdowns | 0.248 | 0.220 | 0.229 |

     | Correlation of DraftKings points | Real (± sd) | Step 2 | Step 3 |
     |----------------------------------|------------:|-------:|-------:|
     | Quarterback with wide receiver 1 | +0.376 ± 0.016 | +0.397 | +0.414 |
     | – with wide receiver 3 | +0.228 ± 0.017 | +0.257 | +0.243 |
     | Running back 1 with tight end 1 | −0.012 ± 0.017 | −0.023 | −0.043 |
     | Wide receiver 1 with wide receiver 2 | +0.079 ± 0.019 | +0.023 | +0.018 |
     | – with wide receiver 3 | −0.037 ± 0.017 | −0.023 | −0.045 |
     | – with tight end 1 | −0.019 ± 0.017 | −0.025 | −0.041 |
     | Wide receiver 2 with wide receiver 3 | 0.000 ± 0.017 | +0.014 | +0.002 |
     | Quarterback with the other team's running back 1 | +0.048 ± 0.019 | −0.002 | +0.009 |
     | – with their tight end 1 | +0.068 ± 0.017 | +0.039 | +0.028 |
     | Wide receiver 1 with the other team's wide receiver 1 | +0.090 ± 0.028 | +0.033 | +0.035 |
     | – with their defence | −0.201 ± 0.017 | −0.164 | −0.169 |

     These are the correlations that moved by 0.01 or more, and those that miss real by more
     than 2 sd at step 2 or now: four at each. Two of step 2's are now just inside (the two
     teams' first wide receivers, 1.99 sd, and a first wide receiver with the other defence,
     1.86), and two are new (the quarterback with the first wide receiver, 2.41, and with the
     other team's first tight end, 2.34). The other 15 of the 26 moved by less than 0.01. Most
     of the moves are within the two seeds' own differences, which average 0.022 (at most
     0.050: the two quarterbacks, +0.181 and +0.131).
   - **Where the misses come from.**
     - **The quarterback with the first wide receiver.** +0.414 against +0.376 (step 2 +0.397;
       the two seeds +0.402 and +0.425). It is not the team-games real teams split between two
       quarterbacks: where one threw 95% of the passes or more (87.6% of them), real first
       wide receivers' points correlate with their quarterback's +0.380, as over all. Real
       first wide receivers leave some games partway through, and with the exits off the
       layer's play every game to its end (step 5).
     - **The first and second wide receivers.** +0.018 against +0.079. Their shares go
       together as real ones do: around what the shares give, their targets correlate −0.223
       against −0.227 (above). What's missing is the team's passing. Real teams' targets
       spread more from game to game than the engine's (sd 7.9 a game against 7.0), so real
       first and second wide receivers' targets go together +0.124 and the engine's +0.07; and
       real teams' yards a pass swing more beyond chance (0.96 against 0.84; step 1). That is
       the engine's, not the layer's (gap 6).
     - **The regulars' targets spread a little wide.** First wide receivers', tight ends' and
       first running backs' targets now spread wider than real ones' (sd 3.66 against 3.52,
       3.18 against 2.99, 2.57 against 2.46), though around what the shares give they spread
       as real ones' do with their usual players. Real counts fall back toward the role's
       average, the more so in games missing a regular (above), and the layer's don't:
       replayed on the real plays, a first wide receiver's sd is 0.20 over real with the usual
       players and 0.45 over in games missing a regular (step 5). With their targets, first
       tight ends' 99th percentile is now over real (32.5 against 30.6).
     - **First running backs' carries.** 14.5 a game against 14.3 (step 2 13.8): with the
       exits off they get every carry their share gives, and the engine's teams run a little
       more than real ones (24.6 designed carries a team against 24.3; gap 1). Their rushing
       touchdowns rose with them, to 0.503 against 0.478 (step 2 0.472).
   - **Speed and tests.**
     - The swings are drawn once a game and cost nothing measurable: the engine is about 7%
       slower with the layer, as at step 2. Timed in turn four times each, 2,000 games took
       6.97 to 7.12 seconds with it (7.08 on average) and 6.54 to 6.74 without (6.62). The
       measure takes about 4 minutes (216 seconds timed alone).
     - `tests/test_players.py`, as at step 2 and also: each side's players are placed in the
       swing roles as the measure ranks them (backs by targets and carries, a receiver with
       carries still a receiver; other quarterbacks, other players and empty slots); over
       20,000 games each role's draws spread as `SWING` says, a back's two go together as
       `SWING_BACK` says and the first two wide receivers' targets as `SWING_WR` says, the
       swings keep each player's share of the ball on average and move it from game to game,
       and `swing={}` draws none; a game's draws hold through all its plays; and players leave
       games only when given rates. The engine's tests pass as before.
   - **What's left.** What players do with the ball (step 4), as at step 2. Players don't
     leave games, who takes over when a regular misses one is the shares' alone, and the
     quarterback who throws doesn't change with the game (step 5); once players leave again,
     the swings are sized again. The first and second wide receivers move together too little
     with the team's passing, which spreads too little from game to game (gap 6). The rest is
     as at step 1.
4. **What players do with the ball.** Done. Who got the ball shows in how the play ended,
   beyond its situation: first running backs get 10% of a team's targets but 25% of those
   caught and run 20 yards or more after the catch, and quarterbacks 6% of the designed
   carries but 19% of the touchdowns from 1 or 2 yards out. What lasts from one half of a
   season to the other is each role's share of each result, not a player's own beyond it; and
   a quarterback's own sacks and scrambles beyond the team's, but not their interceptions. The
   layer now draws who got each target and designed carry by how the play ended as well as by
   its situation, and the replays move each game's sack and scramble habits toward its
   quarterback's (Players, under What the engine does now). On the real plays the lifts now
   hand each role about the yards and touchdowns real ones had: first running backs 18.9
   receiving yards a game against 19.1 (step 3 17.4) and 0.101 receiving touchdowns against
   0.109 (0.084), quarterbacks 0.111 touchdowns on designed carries against 0.119 (0.089). In
   the measure first running backs', first wide receivers' and first tight ends' points gain
   1.5–3.5% in mean, toward real, and second and third wide receivers' lose 2%. Every receiver
   is still short of real ones' yards, by up to 2.6 a game: the engine's teams pass for 225.5
   yards a game against 234.6 (gap 6).
   - **What lasts.** As at step 2, lifts were fitted on one half of each 2021–26 season and
     scored on the other half's plays, and on each game's plays with lifts from all the other
     games, by the log loss of who got each target and designed carry. How a play ended is one
     more situation. A target is not caught (incomplete or intercepted); caught, with the
     receiver running 0 yards or less after the catch, 1–2, 3–5, 6–9, 10–19 or 20 or more; or
     a touchdown, from 5 yards out or less or from farther. A designed carry gains −1 yards or
     less, 0, 1–2, 3–4, 5–6, 7–9, 10–14, 15–19 or 20 or more, or scores, from 1–2, 3–5 or 6 or
     more yards out. The engine plays each play before the layer gives anyone the ball, so the
     layer can pick by how it ended: a role whose players make more of the ball gets more of
     the plays that went well, and its players then make as much of it as real ones.

     | Who gets the ball, picked by | Targets: other half | Each game | Carries: other half | Each game |
     |------------------------------|--------------------:|----------:|--------------------:|----------:|
     | Their share alone | 2.0829 | 2.0829 | 1.1193 | 1.1193 |
     | Step 2's lifts (and step 3's) | 1.9178 | 1.9038 | 1.0699 | 1.0652 |
     | – each role's lift steadied | 1.9133 | 1.9028 | 1.0645 | 1.0642 |
     | – and their role's lifts by result (played) | 1.9097 | 1.8990 | 1.0569 | 1.0567 |
     | – the same, nothing steadied | 1.9146 | 1.9005 | 1.0647 | 1.0589 |
     | – and their own by result, shrunk by 30 | 1.9121 | 1.9033 | 1.0611 | 1.0593 |
     | – shrunk by 300 | 1.9098 | 1.8994 | 1.0574 | 1.0569 |
     | – shrunk by 1,000 | 1.9097 | 1.8991 | 1.0571 | 1.0568 |

     Steadied, a role's lift at a level is the targets or carries its players got there plus 2
     over what the rest of the model gives them there plus 2 (`roles.ROLE_PRIOR`). A result
     splits each role's plays over many more levels, and a role nobody gave the ball at one in
     the fitted games would never get it there; where one then did, in the other half, the log
     loss counts it as impossible. Steadied, step 2's lifts predict a little better too, and
     by result the roles' lifts predict the other half 0.0036 a target and 0.0076 a carry
     better still: 0.0081 and 0.0130 better than step 2's in all. A steadying of 2 predicted
     best; 5 and 10 about as well, and 20 and 50 worse for carries. Results split otherwise
     predicted within 0.0001 of the played ones: touchdowns as one level or split further by
     distance, interceptions apart from other incompletions. A player's own lifts by result,
     shrunk toward their role's, predict the other half worse than their role's at every
     pseudo-count tried (5 to 1,000), by less the harder they are shrunk, and so do coarser
     ones (a target not caught, caught with 5 yards or less after the catch, or more; a carry
     of 2 yards or less, 3 to 9, or more). Over half a season what a player makes of the ball
     beyond what their role makes is mostly chance.
   - **The roles' share of each result** (the measure below; real / simulated):

     | Share of the team's targets | Real | Simulated |
     |-----------------------------|-----:|----------:|
     | Not caught: running back 1 / wide receiver 1 / tight end 1 | 0.069 / 0.261 / 0.137 | 0.068 / 0.264 / 0.140 |
     | Caught, 0 yards or less after the catch: running back 1 / wide receiver 1 | 0.056 / 0.295 | 0.062 / 0.290 |
     | 10–19 after: running back 1 / wide receiver 1 | 0.215 / 0.179 | 0.204 / 0.187 |
     | 20 or more after: running backs 1 / 2 | 0.246 / 0.118 | 0.217 / 0.105 |
     | – wide receivers 1 / 2 / 3 | 0.178 / 0.103 / 0.062 | 0.193 / 0.111 / 0.070 |
     | Touchdown from 5 or less: wide receiver 1 / tight end 1 / running back 1 | 0.227 / 0.189 / 0.073 | 0.240 / 0.188 / 0.079 |
     | Touchdown from 6 or more: wide receiver 1 / tight end 1 / running back 1 | 0.278 / 0.161 / 0.075 | 0.279 / 0.168 / 0.066 |

     | Share of the team's designed carries: running back 1 / 2 / quarterback | Real | Simulated |
     |------------------------------------------------------------------------|-----:|----------:|
     | A gain of 0 | 0.539 / 0.225 / 0.124 | 0.545 / 0.228 / 0.118 |
     | 20 or more | 0.628 / 0.203 / 0.042 | 0.615 / 0.208 / 0.046 |
     | Touchdown from 1–2 | 0.537 / 0.182 / 0.194 | 0.555 / 0.193 / 0.178 |
     | Touchdown from 3–5 | 0.620 / 0.211 / 0.087 | 0.620 / 0.208 / 0.100 |
     | Touchdown from 6 or more | 0.549 / 0.199 / 0.100 | 0.553 / 0.212 / 0.092 |

     The engine's shares by result follow real ones', most within 0.01. The furthest off is
     first running backs' share of the longest gains after the catch (0.217 against 0.246),
     which the receivers take. On the real plays, each play's yards and touchdowns shared out
     by the chances the lifts give each player of having had the ball (each game's lifts from
     the other games), the results put each role within 0.8 yards a game of real ones:

     | On the real plays, a game | Real | Step 3's lifts | Step 4's |
     |---------------------------|-----:|---------------:|---------:|
     | Quarterback: yards on designed carries | 4.68 | 5.38 | 5.08 |
     | – touchdowns on them | 0.119 | 0.089 | 0.111 |
     | Running back 1: rushing yards | 62.33 | 61.31 | 61.59 |
     | – rushing touchdowns | 0.478 | 0.497 | 0.485 |
     | – receiving yards | 19.07 | 17.44 | 18.94 |
     | – receiving touchdowns | 0.109 | 0.084 | 0.101 |
     | Running back 2: rushing touchdowns | 0.166 | 0.186 | 0.171 |
     | Wide receiver 1: receptions | 5.03 | 4.98 | 5.10 |
     | – receiving yards | 64.17 | 63.16 | 64.14 |
     | – rushing yards | 1.28 | 0.99 | 1.33 |
     | Wide receiver 2: receiving yards | 42.64 | 43.51 | 41.97 |
     | Wide receiver 3: receiving yards | 25.60 | 26.29 | 25.00 |
     | Other wide receivers: receiving yards | 16.95 | 19.28 | 17.44 |
     | Tight end 1: receptions | 3.42 | 3.34 | 3.41 |
     | – receiving yards | 36.20 | 34.88 | 36.49 |
     | – receiving touchdowns | 0.248 | 0.229 | 0.247 |

   - **The quarterback's sacks, scrambles and interceptions.** How a team's dropbacks end is
     its habit, a sack or a scramble at the team's rates (phase 2 step 5), moved by each
     game's line (step 10). Each 2021–26 team-game's dropbacks were scored by the
     log-likelihood of their sacks and scrambles, and its passes by their interceptions, over
     the league's rates (6.47% and 4.92% of dropbacks, 2.29% of passes), at rates from outside
     the game's half-season: the team's, and the quarterback's own who threw for it that game,
     on their dropbacks with any team, each shrunk toward the league's.

     | Gain over the league's rates, per 1,000 dropbacks | Sacks | Scrambles |
     |---------------------------------------------------|------:|----------:|
     | The team's, in the season's other half | +0.76 | +4.15 |
     | The team's, outside the half-season | +0.52 | +2.45 |
     | The quarterback's own, outside the half-season | +1.11 | +5.44 |
     | Three parts the quarterback's to one the team's in the other half (played) | +1.19 | +5.65 |

     A quarterback's own rates last beyond the team's: they predict the half better than the
     team's in the season's other half, and blended three to one with it in the log-odds
     better still. Their interceptions don't: the team's rate in the other half gains 0.02 per
     1,000 passes over the league's and the quarterback's own 0.03, each at its best
     pseudo-count (3,000 passes). One thing about interceptions does last. In team-games whose
     quarterback had thrown under half of the team's dropbacks in the season's other half (667
     of them, 21%), they threw 2.75% of their passes to the other side, where the team's rate
     there gives 2.32%: 0.88 interceptions a game (the usual quarterbacks 0.72, at 2.16%
     against 2.28%), while their sacks and scrambles kept to the team's (7.33% against 7.31%,
     and 5.15% against 5.00%). That goes with the quarterback who throws changing (step 5).

     So in the replays each game's sack and scramble habits move by three-quarters of the gap,
     in the log-odds, between the quarterback's own rate and the team's in the season's other
     half (`roles.PASSER_WEIGHT`): the quarterback's shrunk toward the league's by 300
     dropbacks for sacks and 100 for scrambles (`roles.PASSER_PRIOR`), the team's as the
     engine shrinks its habits (by about 413 and 68 dropbacks), and a quarterback with no
     dropbacks outside the half-season counted as the league's. The moves have an sd of 0.14
     for sacks and 0.25 for scrambles. Joe Flacco's games for Cleveland in the odd weeks of
     2023, say, scramble 1.12 less in the log-odds than the team's habit there has it (about a
     third as often) and are sacked 0.24 less. The QualityMap then holds each game to its line
     with its habits as moved.
   - **The change.**
     - `players.SITUATIONS` has two more: `catch`, a target's result (`players.YAC_EDGES`
       bands the yards after the catch), and `gain`, a designed carry's
       (`players.GAIN_EDGES`). `situation` places plays in them from the play's completion,
       yards, air yards, touchdown and yard line, the engine's or real ones; a play whose
       record lacks any of them is at no level, as in the other situations. They are the last
       of `TARGET_DIMS` and `CARRY_DIMS`, so `Box` weighs each pick by them as by the others,
       and counts each player's targets and carries at their levels with `track`. A two-point
       try's result is not given.
     - `roles.situational_lifts` steadies a role's lift at each level, in every situation, by
       `ROLE_PRIOR` (2; `prior=0` for none). The results' lifts are the roles' alone:
       `roles.KAPPA` gives players their own only by depth, as before. `roles.play_levels`
       passes the real plays' results.
     - `roles.dropback_records` counts each passer's dropbacks, sacks and scrambles with each
       team in each half-season, and `roles.passer_shifts` turns them into each game's moves.
       `teams.replay` takes them as `shifts`, added to each game's habits before its plan
       follows its line and the QualityMap sets its strength. `roles.replay_players` passes
       them when given the records (`passers`), as `python -m scrimmage players` does; `teams`
       replays as before.
   - **Results** (as at step 1; real / step 3 / step 4):

     | DraftKings points | Mean | sd | 90th percentile | 99th percentile |
     |-------------------|-----:|---:|----------------:|----------------:|
     | Quarterback | 17.30 / 17.18 / 17.21 | 8.51 / 7.83 / 7.81 | 28.6 / 27.8 / 27.8 | 39.6 / 39.0 / 38.6 |
     | Running back 1 | 14.71 / 14.10 / 14.31 | 9.06 / 8.78 / 8.81 | 27.2 / 26.2 / 26.4 | 41.2 / 41.0 / 40.5 |
     | Running back 2 | 6.20 / 6.23 / 6.16 | 6.09 / 5.89 / 5.81 | 14.3 / 14.2 / 13.9 | 27.2 / 26.6 / 26.0 |
     | Wide receiver 1 | 14.54 / 13.85 / 14.11 | 9.50 / 9.27 / 9.37 | 27.9 / 27.0 / 27.6 | 42.5 / 41.9 / 41.8 |
     | Wide receiver 2 | 9.51 / 9.32 / 9.13 | 7.72 / 7.65 / 7.59 | 20.0 / 19.8 / 19.4 | 34.3 / 34.6 / 34.2 |
     | Wide receiver 3 | 5.76 / 5.67 / 5.54 | 6.00 / 5.87 / 5.75 | 13.9 / 13.6 / 13.3 | 26.4 / 26.0 / 26.1 |
     | Tight end 1 | 8.68 / 8.29 / 8.58 | 7.02 / 7.02 / 7.20 | 17.9 / 17.5 / 18.2 | 30.6 / 32.5 / 32.2 |
     | Defence | 6.33 / 6.32 / 6.36 | 5.61 / 5.36 / 5.37 | 14.0 / 13.5 / 14.0 | 22.0 / 21.5 / 22.5 |

     | A game (sd) | Real | Step 3 | Step 4 |
     |-------------|-----:|-------:|-------:|
     | Quarterback: passing yards | 224.3 | 225.8 | 225.5 |
     | – interceptions | 0.701 | 0.770 | 0.775 |
     | – carries, scrambles included | 3.13 (2.85) | 3.19 (2.58) | 3.24 (2.67) |
     | – designed carries | 1.406 | 1.371 | 1.416 |
     | – scrambles | 1.728 | 1.815 | 1.823 |
     | – rushing yards | 17.7 (20.7) | 18.4 (17.8) | 18.1 (17.7) |
     | – rushing touchdowns | 0.183 | 0.166 | 0.177 |
     | Running back 1: rushing yards | 62.3 | 61.0 | 61.2 |
     | – rushing touchdowns | 0.478 | 0.503 | 0.492 |
     | – receiving yards | 19.1 | 16.6 | 17.9 |
     | – receiving touchdowns | 0.109 | 0.080 | 0.098 |
     | Running back 2: rushing touchdowns | 0.167 | 0.193 | 0.177 |
     | – receiving yards | 10.2 | 9.1 | 9.8 |
     | Wide receiver 1: receptions | 5.03 | 4.83 | 4.98 |
     | – receiving yards | 64.2 | 60.6 | 61.6 |
     | – rushing yards | 1.29 | 1.01 | 1.28 |
     | Wide receiver 2: receiving yards | 42.6 | 41.7 | 40.0 |
     | Wide receiver 3: receiving yards | 25.6 | 25.3 | 24.0 |
     | Tight end 1: receptions | 3.42 | 3.33 | 3.39 |
     | – receiving yards | 36.2 | 34.3 | 35.6 |
     | – receiving touchdowns | 0.248 | 0.229 | 0.246 |

     | Correlation of DraftKings points | Real (± sd) | Step 3 | Step 4 |
     |----------------------------------|------------:|-------:|-------:|
     | Quarterback with wide receiver 1 | +0.376 ± 0.016 | +0.414 | +0.407 |
     | – with the defence | −0.061 ± 0.021 | −0.052 | −0.064 |
     | Running back 1 with running back 2 | −0.107 ± 0.017 | −0.126 | −0.116 |
     | – with tight end 1 | −0.012 ± 0.017 | −0.043 | −0.022 |
     | – with the defence | +0.065 ± 0.017 | +0.076 | +0.064 |
     | Wide receiver 1 with wide receiver 2 | +0.079 ± 0.019 | +0.018 | +0.015 |
     | – with wide receiver 3 | −0.037 ± 0.017 | −0.045 | −0.058 |
     | – with the defence | −0.015 ± 0.019 | −0.050 | −0.060 |
     | Quarterback with the other team's quarterback | +0.179 ± 0.028 | +0.156 | +0.170 |
     | – with their running back 1 | +0.048 ± 0.019 | +0.009 | +0.018 |
     | – with their tight end 1 | +0.068 ± 0.017 | +0.028 | +0.063 |
     | – with their defence | −0.436 ± 0.014 | −0.460 | −0.440 |
     | Running back 1 with the other team's running back 1 | −0.066 ± 0.024 | −0.093 | −0.073 |
     | – with their wide receiver 1 | −0.010 ± 0.018 | +0.012 | +0.022 |
     | – with their defence | −0.293 ± 0.015 | −0.297 | −0.284 |
     | Wide receiver 1 with the other team's defence | −0.201 ± 0.017 | −0.169 | −0.161 |

     These are the correlations that moved by 0.01 or more, and those that miss real by more
     than 2 sd at step 3 or now: four at each. Two of step 3's are now inside (a quarterback
     with the other team's first running back, 1.66 sd, and with their first tight end, 0.28),
     and two that were just inside at step 3 are now outside (a first wide receiver with their
     own defence, 2.42, and with the other defence, 2.34); the quarterback with the first wide
     receiver is at 2.01 (step 3 2.41). The other 10 of the 26 moved by less than 0.01. Most
     of the moves are within the two seeds' own differences, which average 0.015 (at most
     0.059: the two teams' first wide receivers, +0.010 and +0.070).
   - **Where the misses come from.**
     - **Receiving yards.** Every receiver is short of real ones' yards: first wide receivers
       61.6 a game against 64.2, second 40.0 against 42.6, third 24.0 against 25.6, first
       running backs 17.9 against 19.1. On the real plays the lifts hand each of them within
       0.7 yards of real (above); the engine's teams pass for less. Over 2021–26 they complete
       21.0 passes a game against 21.4 and gain 225.5 yards against 234.6, with fewer of the
       longer gains after the catch (2.63 a game of 10 to 19 yards against 2.79, 0.58 of 20 or
       more against 0.62) and fewer touchdowns from 5 yards out or less (0.38 against 0.43).
       Counted at real yards for each result, the engine's results come to 229.0 yards a game:
       the mix of results is about 5.6 of the 9.1 yards, and fewer yards within each result
       the rest (gap 6). The second and third wide receivers lose most at step 4: on the real
       plays the lifts now give them a little less than real ones had (0.7 and 0.6 yards a
       game; step 3 0.9 and 0.7 more) and the receivers below them a little more (other wide
       receivers and tight ends 0.5 each), and the engine's shortfall comes on top.
     - **The quarterback.** Quarterbacks' points are about real (17.21 against 17.30) because
       two misses cancel. The engine's one quarterback throws all of the team's passes, where
       real first quarterbacks throw for about 96% of the team's yards (224.3 a game of
       234.6), and makes all its scrambles (1.82 a game; real teams 1.84, real first
       quarterbacks 1.73): step 5. The moves of the sack and scramble habits spread their
       carries a little more, toward real (sd 2.67 against 2.85; without the moves 2.61), and
       change little else; their points still spread too narrowly (sd 7.81 against 8.51; step
       1), and so do their rushing yards (17.7 against 20.7).
     - **Wide receivers together, and with the defences.** The first and second wide
       receivers' points still go together too little (+0.015 against +0.079): the team's
       passing (gap 6). A first wide receiver's points go against their own defence's too much
       (−0.060 against −0.015) and against the other defence's too little (−0.161 against
       −0.201), as at step 1 (step 6).
   - **Speed and tests.**
     - The result adds a lift to each pick and costs nothing measurable: the engine is about
       6% slower with the layer (step 3 7%). Timed in turn four times each, 2,000 games took
       6.28 to 6.87 seconds with it (6.64 on average) and 6.00 to 6.39 without (6.25). The
       lifts take about 4 seconds to fit, and the measure about 4 minutes (231 and 232 seconds
       for two seeds run side by side).
     - `tests/test_players.py`, as at step 3 and also: a play's result levels (not caught, the
       yards after the catch, a carry's gain, touchdowns by distance; no level when the record
       lacks them); targets and carries follow lifts by result, and are counted at their
       levels; fitted lifts by result find planted patterns (a tight end who catches
       everything and a receiver who catches half; a back who gains 7 yards a carry and a
       quarterback who gains 1), the same for every player in the role; a role's lift is
       steadied by `ROLE_PRIOR`, which keeps a level nobody got the ball at possible; a
       passer's moves follow their rates and the team's as the formula has them;
       `teams.replay` adds each game's shifts to its habits; and on a model fitted on 2025 the
       simulated catches and carries are counted at their results, touchdowns as the box score
       has them. The engine's tests pass as before.
   - **What's left.** The engine's teams pass for less than real ones, and their passing
     swings too little from game to game (gap 6): every receiver is short of real ones' yards,
     and the first and second wide receivers move together too little. Players don't leave
     games, who takes over when a regular misses one is the shares' alone, and the engine's
     one quarterback throws all the team's passes and makes all its scrambles, where a
     quarterback who doesn't usually throw for the team throws more interceptions (step 5). A
     first wide receiver's points go against their own defence's too much, and against the
     other defence's too little (step 6). The rest is as at step 1.
5. **Players leaving games.** Done. Real players leave games partway through, and the
   quarterback who throws changes with the game: over 2021–25 regulars were injured and not
   back in 1.3% to 2.4% of their games, by role, and in the measure's games the usual
   quarterback threw 95.2% of their team's passes. The layer now has the quarterback who
   throws leave for good with a chance by the period, the margin and whether their side
   trails, the relief throwing after them; has the regular running backs, wide receivers and
   tight end leave with an injury at real regulars' rates; gives most of a player's ball after
   they leave to the player below the starters at their position; and, in a game a regular
   missed, gives most of what their position is short of to its players there. The swings were
   sized again. Quarterbacks' points now spread more (sd 7.96 against 7.81 at step 4; real
   8.51) and come up short more often (under 5 points in 5.1% of games against 3.2%; real
   6.0%), and go with the first wide receiver's about as real ones do (+0.390 against +0.407;
   real +0.376). Their mean fell to 16.67 (real 17.30): they no longer throw every pass, and
   the engine's teams pass for less than real ones (gap 6), which throwing every pass had
   hidden.
   - **Who leaves, and when.** Who was on the field for each play (participation, 2021–25)
     gives each player's last play in a game, and the play-by-play's notes that a player was
     injured on a play say why: 4,545 notes, 1,883 of them on the offence, 98.7% of those
     placed on a player by jersey number (the play's own numbers from 2023, before that the
     week's roster among those on the field). Of the 1,825 offensive player-games with an
     injury, 51.2% came back later in the game. A regular was injured and not back in 2.4% of
     quarterbacks' games, 1.7% and 1.3% of first and second running backs', 2.1%, 1.7% and
     1.4% of first to third wide receivers' and 1.3% of first tight ends'. They left after the
     38th team play at the median, a tenth of them by the 10th and a tenth after the 61st, and
     missed 41% of the game's plays. More regulars stop playing with 10 or more team plays to
     go: in 7.2% of quarterbacks' games (26% of them injured, 41% in a second half 17 or more
     points apart, 33% otherwise), 15.4% of first running backs' (10%, 34% and 56%), 26.6% of
     second running backs' (4%, 14% and 82%), and 6.6% to 8.8% of wide receivers' and first
     tight ends'. For the backs and third wide receivers the rest is mostly rotation, which
     the shares and swings already carry, and regulars rested in wide games are in the lifts
     by state (step 2); so the others leave with injuries only. Leaving matters most to
     quarterbacks: real ones' points spread with an sd of 8.50 over all their games and 8.16
     over those they didn't leave with 10 or more plays to go, where first running backs' read
     8.95 and 8.90 and first wide receivers' 9.45 and 9.36.
   - **The quarterback who throws.** Real teams' other passers had 4.9% of their dropbacks. A
     third of those (1.6% of all dropbacks) came while the usual quarterback was still in the
     game: mostly short spells off the field, in 350 team-games, and about 165 trick plays.
     The rest came after they had left for good: of all the other passers' dropbacks, 22%
     after an injury, 18% in a wide game and 28% otherwise, a benching say. Who leaves follows
     the game. Trailing starters leave more at most margins (injured or benched, and a team
     that lost its starter falls behind); leading ones are rested in the widest leads, so that
     in the last 7:30 87% of the dropbacks of teams 25 or more points ahead were someone
     else's, against 30% of those of teams as far behind. The quarterback who throws now
     leaves for good before a team play (not the side's first) with a chance by the period,
     the margin and whether their side trails (`players.QB_EXIT`). The chances were fitted so
     that, replaying the real plays, each state's share of dropbacks thrown after the usual
     quarterback had left is real ones' (3.33% of all, as real), as are the team-games without
     them for 5% of their dropbacks or more (9.5%; real 9.6%) and for half (2.1%, as real).
     States with few dropbacks share a chance:

     | Chance a team play, trailing / level or leading | 0–8 apart | 9–16 | 17–24 | 25 or more |
     |-------------------------------------------------|----------:|-----:|------:|-----------:|
     | First half | 0.08% / 0.02% | 0.14% / 0.06% | 0.16% / 0.06% | 0.16% / 0.06% |
     | Third quarter | 0.08% / 0.02% | 0.08% / 0.02% | 0.56% / 0.02% | 0.56% / 1.41% |
     | Fourth, more than 7:30 left | 0.08% / 0.02% | 0.53% / 0.20% | 0.53% / 0.20% | 2.72% / 11.7% |
     | Fourth, last 7:30, and overtime | 0.08% / 0.02% | 0.67% / 0.07% | 1.17% / 4.34% | 1.92% / 37.4% |

     | Real dropbacks after the usual quarterback left, trailing / level or leading | 0–8 apart | 9–16 | 17–24 | 25 or more |
     |------------------------------------------------------------------------------|----------:|-----:|------:|-----------:|
     | First half | 0.9% / 0.5% | 1.9% / 0.8% | 2.8% / 1.3% | 0% / 0% |
     | Third quarter | 3.2% / 1.6% | 3.2% / 1.2% | 7.0% / 1.1% | 6.0% / 10.3% |
     | Fourth, more than 7:30 left | 3.2% / 2.0% | 6.8% / 2.5% | 9.7% / 2.2% | 20.3% / 42.5% |
     | Fourth, last 7:30, and overtime | 4.8% / 2.4% | 11.3% / 3.7% | 17.3% / 19.0% | 30.4% / 86.6% |

     From then on the relief throws: the other quarterback with the most dropbacks a game
     (`Rosters.relief`), who also scrambles and takes the passer's designed carries. The
     passer's shares are raised by the 3.3% of the game that leaving takes on average. Chances
     by the margin alone, the same for both sides, fitted on the same plays, gave the same
     measure within the seeds' own differences; the sides are kept because real ones differ.
     Two things about the quarterback are left. A starter who hadn't usually thrown for the
     team leaves more: in team-games whose quarterback had thrown under half of its dropbacks
     in the season's other half (22% of them), 5.3% of the dropbacks came after they left,
     against 2.8% for the usual ones, and the layer, which doesn't know which a passer is,
     gives both the state's chance. And such passers throw more interceptions (step 4): the
     engine already gives them some of that through their games' lines, 2.52% of their passes
     against 2.30% for the usual quarterbacks (real 2.67% and 2.12%). The rest, about 0.1
     interceptions a game in a fifth of team-games, would take the engine: its interceptions
     come with the plays it draws, which no habit moves.
   - **Who takes over.** After a regular left with an injury, most of what their shares would
     still have given them on the plays after went to the players below them at their
     position, as the old engine's backups have it: the fourth wide receiver for any of the
     first three, the second tight end, and for a first running back the second 64% of the
     time and the third 36% (`players.STARTERS`). A pick that would have gone to a player who
     has left now goes to their backup 60% of the time if the backup is still in
     (`players.TAKEOVER`), and is otherwise drawn again among those still in, in proportion.
     On the real plays after each real exit:

     | Of what a regular who left would still have had, went to | Real | The layer |
     |--------------------------------------------------------|-----:|----------:|
     | A first wide receiver's targets: the receivers below the second | 72% | 76% |
     | – the second | 15% | 14% |
     | – other positions | 23% | 22% |
     | A second wide receiver's targets: the receivers below the third | 64% | 78% |
     | – the third | 11% | 12% |
     | – the first | −3% | 19% |
     | – other positions | 41% | 21% |
     | A third wide receiver's targets: the receivers below them | 94% | 67% |
     | – the first and second | 1% | 22% |
     | A first tight end's targets: the tight ends below them | 61% | 66% |
     | – other positions | 42% | 41% |
     | A first running back's carries: the second back | 70% | 69% |
     | – the backs below the second | 27% | 27% |
     | A first running back's targets: the second back | 69% | 43% |
     | – the backs below the second | 3% | 25% |
     | A second running back's carries: the first back | 71% | 40% |
     | – the backs below them | 39% | 64% |

     The shares measure what each player would have had only roughly, so a row can fall below
     0 and a regular's rows can add up to more than all of it. Where most of the ball is lost
     (a first wide receiver's or tight end's targets, a first running back's carries) the
     layer hands it on about as real teams did. It hands on less well a second wide receiver's
     targets, a fifth of which it gives the first where real teams give them to other
     positions, and smaller losses: a third wide receiver's targets, which real teams keep
     among the receivers below, a first running back's few targets, which they give to the
     second back, and a second running back's carries, which they give more to the first. Each
     regular's shares are raised by what leaving takes on average (their rate times 41%), and
     with them the side's other players' are lowered a little.
   - **Games missing a regular.** In 30% of real team-games the running backs' shares add up
     to more than a tenth short of the targets the position usually gets a game, in 29% the
     wide receivers' and in 24% the tight ends': a regular missed the game. The shares used to
     hand that to everyone in proportion. Now most of it goes to the position's players in the
     game, split by the square root of their shares, and the rest to everyone in proportion as
     before (`roles.FILL_IN`, 60%). By the log-likelihood of who got each of 98,462 targets
     and 75,508 designed carries in 2021–26, over the shares alone:

     | Shortfall handed to the position's players | Targets | Designed carries (running backs filled in) |
     |--------------------------------------------|--------:|-------------------------------------------:|
     | 40%, by the square root of their shares | +695 | +161 |
     | 60%, by the square root (played) | +778 | +158 |
     | 80%, by the square root | +780 | +137 |
     | 60%, evenly | +795 | −142 |
     | 60%, by their shares | +524 | +136 |

     An even split predicts targets a little better and carries much worse, and one setting
     serves both. Quarterbacks' carries predict worse with any fill-in (−45 at 60%), so it is
     for running backs, wide receivers and tight ends. In team-games whose shares add up to
     under 85% of the team's targets or designed carries a game, first wide receivers now get
     0.44 targets a game fewer than their shares give (0.61 fewer than the shares alone; step
     3), second wide receivers 0.14 fewer (0.05), first tight ends 0.04 fewer (0.32), third
     wide receivers 0.24 more (0.43) and the receivers below them 0.15 more (0.32); first
     running backs 0.10 carries more (0.00), second running backs 0.08 fewer (0.46 more) and
     the backs below them 0.21 fewer (0.14 more).
   - **The swings, sized again.** Step 3 turned the old exits off and sized each game's swings
     without them. Sized again as at step 3, with players leaving and the fill-in, the spread
     of each class's count around what the shares give, in team-games with their usual
     players, is real ones' within 2.2%:

     | A game's swing | sd in the log: step 3 / step 5 | Spread around the shares: step 5 / real |
     |----------------|-------------------------------:|-----------------------------------------:|
     | Targets: running back 1 | 0.46 / 0.42 | 1.92 / 1.93 |
     | – running back 2 | 0.49 / 0.48 | 1.50 / 1.47 |
     | – other running backs | 0.64 / 0.67 | 1.04 / 1.03 |
     | – wide receiver 1 | 0.24 / 0.22 | 2.77 / 2.75 |
     | – wide receiver 2 | 0.35 / 0.34 | 2.57 / 2.56 |
     | – wide receiver 3 | 0.40 / 0.40 | 2.20 / 2.19 |
     | – other wide receivers | 0.60 / 0.55 | 1.45 / 1.46 |
     | – tight end 1 | 0.23 / 0.21 | 2.27 / 2.26 |
     | – other tight ends | 0.46 / 0.47 | 1.15 / 1.15 |
     | Designed carries: quarterback | 0.34 / 0.19 | 1.19 / 1.20 |
     | – running back 1 | 0.40 / 0.38 | 3.84 / 3.82 |
     | – running back 2 | 0.53 / 0.53 | 3.47 / 3.48 |
     | – other running backs | 0.91 / 0.94 | 1.98 / 2.00 |
     | A back's carries with their targets: running back 1 | correlation 0.38 / 0.31 | 0.137 / 0.135 |
     | – running back 2 | 0.70 / 0.72 | 0.238 / 0.230 |
     | – other running backs | 0.27 / 0.24 | 0.075 / 0.081 |
     | The second wide receiver's targets with the first's | correlation 0.36 / 0.39 | −0.226 / −0.231 |

     The quarterback's carries swing much less: leaving, which step 3's swing stood in for,
     now makes that spread. The swings were fitted with the passer's chances by the margin
     alone; with them by side the spreads and links read the same (the table).
   - **The change.**
     - `players.QB_EXIT` holds the passer's chances by side, period and margin (`QB_MARGINS`,
       `QB_LATE`), and `qb_exit_cell` places the engine's plays or real ones in it. `Box` has
       the passer leave before each play with that chance (`qb_exit`; 0 for none) and records
       the team play they left after in `exit_at`; from then on the relief has their passes,
       scrambles and designed carries.
     - `Rosters.relief` is the other quarterback with the most dropbacks a game (from a `db`
       column; without one, the first other quarterback), or none.
     - `players.EXIT_RATE` again has rates, by swing class: real regulars' over 0.92, since an
       exit drawn after the side's last play doesn't happen. `EXIT_PLAYS` and `EXIT_SHAPE`
       draw the team play they leave after (66 times an even draw to the power 1/1.25).
     - `Box` raises each player's share of the side's targets and designed carries by what
       leaving takes on average (`EXIT_LOST`, 41%, of a game at their class's rate;
       `EXIT_LOSS` for the passer): their weight becomes (1 − p) / (1 − p − loss) times their
       own, p their share, which raises their share by 1 / (1 − loss) were they the only one
       raised.
     - `Box._choose` gives a pick that would have gone to a player who has left to their
       backup with the chance `takeover` (`TAKEOVER`) when the backup is still in, and
       otherwise draws it again among those still in.
     - `players.SWING`, `SWING_BACK` and `SWING_WR` are sized again (above).
     - `roles.expected_usage` adds the fill-in (`fill_in`, `roles.FILL_IN`; 0 for none) at
       `FILL_IN_POSITIONS`, from what each position got a game in the team's other games, and
       `roles.roster_frame` passes each player's dropbacks a game, so the measure's rosters
       have their relief.
   - **Results** (as at step 1; real / step 4 / step 5):

     | DraftKings points | Mean | sd | 90th percentile | 99th percentile |
     |-------------------|-----:|---:|----------------:|----------------:|
     | Quarterback | 17.30 / 17.21 / 16.67 | 8.51 / 7.81 / 7.96 | 28.6 / 27.8 / 27.4 | 39.6 / 38.6 / 37.8 |
     | Running back 1 | 14.71 / 14.31 / 14.30 | 9.06 / 8.81 / 8.87 | 27.2 / 26.4 / 26.8 | 41.2 / 40.5 / 40.4 |
     | Running back 2 | 6.20 / 6.16 / 6.24 | 6.09 / 5.81 / 5.87 | 14.3 / 13.9 / 13.9 | 27.2 / 26.0 / 27.3 |
     | Wide receiver 1 | 14.54 / 14.11 / 14.13 | 9.50 / 9.37 / 9.36 | 27.9 / 27.6 / 27.6 | 42.5 / 41.8 / 41.3 |
     | Wide receiver 2 | 9.51 / 9.13 / 9.06 | 7.72 / 7.59 / 7.41 | 20.0 / 19.4 / 18.9 | 34.3 / 34.2 / 33.8 |
     | Wide receiver 3 | 5.76 / 5.54 / 5.51 | 6.00 / 5.75 / 5.71 | 13.9 / 13.3 / 13.2 | 26.4 / 26.1 / 25.4 |
     | Tight end 1 | 8.68 / 8.58 / 8.54 | 7.02 / 7.20 / 6.94 | 17.9 / 18.2 / 17.8 | 30.6 / 32.2 / 31.4 |
     | Defence | 6.33 / 6.36 / 6.36 | 5.61 / 5.37 / 5.37 | 14.0 / 14.0 / 14.0 | 22.0 / 22.5 / 22.5 |

     | A game (sd) | Real | Step 4 | Step 5 |
     |-------------|-----:|-------:|-------:|
     | Quarterback: passes | 31.4 (9.4) | 32.9 (7.3) | 31.9 (8.0) |
     | – passing yards | 224.3 (80.9) | 225.5 (68.0) | 219.0 (71.9) |
     | – passing touchdowns | 1.408 | 1.417 | 1.367 |
     | – interceptions | 0.701 | 0.775 | 0.747 |
     | – carries, scrambles included | 3.13 (2.85) | 3.24 (2.67) | 3.18 (2.61) |
     | – designed carries | 1.406 | 1.416 | 1.415 |
     | – scrambles | 1.728 | 1.823 | 1.767 |
     | – rushing yards | 17.7 (20.7) | 18.1 (17.7) | 17.6 (17.5) |
     | Running back 1: carries | 14.29 | 14.49 | 14.39 |
     | – rushing yards | 62.3 | 61.2 | 61.0 |
     | – receiving yards | 19.1 | 17.9 | 18.0 |
     | Running back 2: carries | 5.94 | 6.05 | 6.12 |
     | – rushing touchdowns | 0.167 | 0.177 | 0.182 |
     | Wide receiver 1: targets | 7.72 (3.52) | 7.76 (3.63) | 7.73 (3.60) |
     | – receiving yards | 64.2 | 61.6 | 61.5 |
     | Wide receiver 2: targets | 5.32 (3.06) | 5.28 (3.19) | 5.25 (3.11) |
     | – receiving yards | 42.6 | 40.0 | 39.7 |
     | Wide receiver 3: receiving yards | 25.6 | 24.0 | 24.0 |
     | Tight end 1: targets | 4.84 (2.99) | 4.87 (3.19) | 4.88 (3.04) |
     | – receiving yards | 36.2 | 35.6 | 35.6 |

     | Correlation of DraftKings points | Real (± sd) | Step 4 | Step 5 |
     |----------------------------------|------------:|-------:|-------:|
     | Quarterback with wide receiver 1 | +0.376 ± 0.016 | +0.407 | +0.390 |
     | – with wide receiver 2 | +0.358 ± 0.018 | +0.337 | +0.322 |
     | – with wide receiver 3 | +0.228 ± 0.017 | +0.246 | +0.216 |
     | – with the defence | −0.061 ± 0.021 | −0.064 | −0.044 |
     | Running back 1 with running back 2 | −0.107 ± 0.017 | −0.116 | −0.133 |
     | – with tight end 1 | −0.012 ± 0.017 | −0.022 | −0.038 |
     | Wide receiver 1 with wide receiver 2 | +0.079 ± 0.019 | +0.015 | +0.013 |
     | – with tight end 1 | −0.019 ± 0.017 | −0.050 | −0.025 |
     | – with the defence | −0.015 ± 0.019 | −0.060 | −0.055 |
     | Wide receiver 2 with wide receiver 3 | 0.000 ± 0.017 | +0.002 | −0.023 |
     | Quarterback with the other team's quarterback | +0.179 ± 0.028 | +0.170 | +0.140 |
     | – with their tight end 1 | +0.068 ± 0.017 | +0.063 | +0.046 |
     | Running back 1 with the other team's running back 1 | −0.066 ± 0.024 | −0.073 | −0.054 |
     | – with their wide receiver 1 | −0.010 ± 0.018 | +0.022 | +0.002 |
     | Wide receiver 1 with the other team's defence | −0.201 ± 0.017 | −0.161 | −0.157 |

     These are the correlations that moved by 0.01 or more, twelve of them, and those that
     miss real by more than 2 sd: four, as at step 4. The quarterback with the first wide
     receiver is now inside (0.9 sd off; step 4 2.0) and with the second just outside (2.04;
     step 4 1.2); the first wide receiver with the second (3.6) and with both defences (2.1
     and 2.6) miss as before. The two seeds differ by 0.019 on average (at most 0.054: a first
     running back with the other team's first wide receiver, −0.025 and +0.029). The other
     roles' means moved within the seeds' own differences; of their spreads, first tight ends'
     moved toward real (sd 6.94 against 7.20; real 7.02) and second wide receivers' away (7.41
     against 7.59; real 7.72), each about as much as the two seeds differ. The roles, which
     come from the shares, now with the fill-in, are the same players as at step 4 in all but
     9 of the real games' 21,722.
   - **Where the misses come from.**
     - **The quarterback's mean.** Quarterbacks now throw 31.9 passes a game (real 31.4; step
       4 32.9, every pass) for 219.0 yards (real 224.3; step 4 225.5): 6.87 yards a pass where
       real ones gain 7.14, as the engine's teams gain 6.86 where real ones gain 7.10 (gap 6).
       Throwing every pass had made up for it. So their points fell 0.54 (to 16.67; real
       17.30); phase 4 sets each player's mean from props and projections.
     - **Their spread.** It is nearer real, and the bottom of it most: under 5 points in 5.1%
       of games (real 6.0%, step 4 3.2%) and under 10 in 20.8% (20.3%, 18.1%), and their
       passes spread with an sd of 8.0 (real 9.4, step 4 7.3). The top moved away a little
       with the mean: 30 points or more in 5.9% of games (real 7.5%, step 4 6.5%). Their
       rushing yards still spread too narrowly (17.5 against 20.7).
     - **Correlations.** Replayed with nobody leaving, the same games (the layer's draws
       differ, the games don't) give the quarterback with the first wide receiver +0.416, the
       second +0.345, the third +0.247 and the other quarterback +0.168. Leaving takes 0.023
       to 0.031 off each and puts the first and second running backs 0.016 further apart
       (−0.133 against −0.118). Real exits pull the same way: over 2021–25 the quarterback
       goes with the second wide receiver at +0.357, and at +0.377 in team-games whose
       quarterback didn't leave with 10 or more plays to go; the two quarterbacks at +0.183,
       and +0.244 where neither left; though games someone leaves are more often wide ones, so
       these don't measure what leaving does. Where the layer's quarterback leaves, the relief
       throws the plays the starter would have, and real teams' other passers gain 6.4 yards a
       pass against their usual quarterback's 7.1; the layer can't change the game.
     - **Means.** Replayed on the real plays, first running backs get 0.11 carries a game
       fewer than their shares and lifts give (step 3 0.04 fewer) and the backs below the
       second 0.08 more (0.04 more): a regular's ball after they leave goes mostly to the
       players below them, and raising each player's shares by what they themselves lose
       doesn't take it back from those players. Every other class is within 0.05 of a target
       or carry a game. Quarterbacks other than the one who throws are on 22.8% of team-games'
       rosters, with shares from games that include ones they started: those give them 1.08
       designed carries a game where they had 0.48. That was there before, and now the relief
       also takes the passer's designed carries after they leave.
   - **Speed and tests.**
     - Leaving costs little: timed in turn four times each, 2,000 games took 6.69 to 7.07
       seconds with step 5's layer (6.88 on average), 6.48 to 6.87 with step 4's (6.76) and
       5.91 to 6.16 without (6.05). The layer costs about 14% on this machine (step 4's 12%;
       timed at step 4, 6%). A profile puts the passer's exits and the backups at about 0.1
       seconds of 2,000 games; the lifts take the most of the layer's time. The measure takes
       about 4 minutes (237 and 236 seconds for two seeds side by side).
     - `tests/test_players.py`, as at step 4 and also: a position short of what it usually
       gets hands the shortfall to its players by the square root of their shares, and nobody
       else's shares move; regulars leave at their class's rates, after a team play drawn as
       `EXIT_PLAYS` and `EXIT_SHAPE` have it, with their shares raised as the formula has it,
       and nobody leaves without rates; a pick that would have gone to a player who left goes
       to their backup as `TAKEOVER` has it; the passer leaves only in the states and on the
       side the chances give, never before the side's first play, after which the relief
       throws, scrambles and takes their designed carries and another quarterback throws
       nothing; and simulated lines add up with a relief on the roster, who throws some of the
       passes in some games. The engine's tests pass as before.
   - **What's left.** The game doesn't change when a player leaves: the relief throws the
     plays the starter would have, and the quarterback's points go with their receivers' and
     the other quarterback's less than without exits, with the second wide receiver's just
     over 2 sd below real. The layer doesn't know which passers are new to the team, who leave
     nearly twice as often and throw more interceptions (the lines give about two-fifths of
     the extra); short spells off the field and trick plays (1.6% of dropbacks) are the
     passer's. When a second running back leaves, the layer gives the first less of their
     carries than real teams did, and when a second wide receiver leaves, the first more of
     their targets; and the quarterbacks who don't throw have too many designed carries. The
     engine's teams pass for less than real ones, which now shows in the quarterback's points
     (gap 6). A first wide receiver's points go against their own defence's too much, and
     against the other defence's too little (step 6). The rest is as at step 4.
6. **Defences.** Done. The engine's defences score as real ones do by the line, within 2
   standard errors in five of its six bands, and their sacks, takeaways and touchdowns average
   within 3% of real ones'; they allow 0.4 points fewer (21.5 against 21.9), as the engine's
   offences score their lines and real ones scored 0.3 over theirs in these seasons. Around
   the line the engine's spread too narrowly (sd 5.37 against 5.62, and 20 points or more in
   2.2% of games against 2.7%), and part of that was sacks: a real offence's sacks swing from
   game to game more than the engine's did, and a game it is sacked more in is one it scores
   less in. Each offence's sack habit now moves by a draw of its own each game, after the line
   has set its edge. Its sacks spread as real ones do (variance 3.03 against 3.06; step 5
   2.66), and the defence's points more (sd 5.51, 20 or more in 2.4% of games). The engine
   also counts the clock in whole seconds now when it puts a play in a late window, as its log
   does (below). Nothing about a defence lasts from one half of a season to the other beyond
   what its line and the offences' habits give the engine. Its record against a position lasts
   in two places, running backs' targets and wide receivers' yards a target, worth a few
   tenths of a point a game to a player, which phase 4's projections carry.
   - **By the line.** Every 2021–26 regular-season game, real against the measure's replays
     (step 1; two seeds of two replays each, the players left out since they don't change the
     games), by the points the line expects of the other offence. A defence's points a game,
     the real figures' standard errors running from 0.19 to 0.32:

     | The other offence's line | Real games | Points: real / step 5 / step 6 | sd: real / step 5 / step 6 |
     |--------------------------|-----------:|-------------------------------:|---------------------------:|
     | Under 17.5 | 330 | 9.10 / 8.68 / 8.70 | 5.78 / 5.53 / 5.88 |
     | 17.5 to 20 | 521 | 7.87 / 7.82 / 7.90 | 5.73 / 5.50 / 5.65 |
     | 20 to 22.5 | 710 | 7.14 / 6.76 / 6.95 | 5.73 / 5.32 / 5.26 |
     | 22.5 to 25 | 732 | 5.44 / 5.90 / 5.93 | 5.00 / 5.05 / 5.30 |
     | 25 to 27.5 | 511 | 4.69 / 5.05 / 4.94 | 5.02 / 4.93 / 4.97 |
     | 27.5 or more | 300 | 3.70 / 3.67 / 3.71 | 4.89 / 4.58 / 4.83 |

     Step 6's bands are within 1.3 of their real figures' standard errors but one: against
     offences expected to score 22.5 to 25 the engine's defences score 5.9 at both steps where
     real ones score 5.4 (2.7 standard errors; step 5 2.5). Real ones' points fall 1.70 from
     the band before it, where between the other bands they fall 0.73 to 1.23 and the engine's
     about a point, so part of that looks like real games' own noise. Against the weakest
     offences the engine's defences score 8.7 where real ones score 9.1 (1.2 standard errors),
     since the engine's weakest offences score over their lines (gap 5). A point more on the
     other offence's line costs a real defence 0.43 points (± 0.03) and the engine's 0.38 at
     both steps, through the points it allows: real ones rise 1.01 a point of line, the
     engine's 0.95. Its sacks fall 0.086 a point of line, the engine's 0.082 and 0.078.
   - **The parts** (the same games; a game, sd in brackets):

     | A defence's game | Real | Step 5 | Step 6 |
     |------------------|-----:|-------:|-------:|
     | DraftKings points | 6.33 (5.62) | 6.36 (5.37) | 6.41 (5.51) |
     | – under 0 | 7.4% | 5.9% | 6.4% |
     | – 15 or more | 9.0% | 8.0% | 8.7% |
     | – 20 or more | 2.7% | 2.2% | 2.4% |
     | Sacks | 2.41 (1.75) | 2.34 (1.63) | 2.35 (1.74) |
     | – none | 12.2% | 11.4% | 13.1% |
     | – 7 or more | 2.4% | 1.5% | 2.2% |
     | – a dropback | 6.47% | 6.32% | 6.33% |
     | Takeaways | 1.20 (1.13) | 1.24 (1.14) | 1.23 (1.13) |
     | Touchdowns, defensive and return | 0.126 | 0.122 | 0.127 |
     | Safeties | 0.024 | 0.021 | 0.020 |
     | Points allowed | 21.9 (9.66) | 21.6 (9.40) | 21.5 (9.47) |
     | The other offence's dropbacks | 37.3 (8.46) | 37.0 (7.82) | 37.0 (7.74) |
     | Sacks with points allowed (correlation) | −0.338 | −0.303 | −0.313 |
     | Takeaways with points allowed | −0.294 | −0.240 | −0.240 |

   - **What lasts.** Each real game against the engine's mean of the same game (its four
     replays), and each defence's two half-seasons as the measure splits them: 192
     defence-seasons with both. Beyond what the engine gives it, a defence's sacks in one half
     go with its sacks in the other at r = 0.13 (± 0.07), its interceptions at 0.17 (± 0.07),
     its fumbles at −0.09, its touchdowns at 0.00, the points it allows at −0.08 and its
     DraftKings points at −0.02 (± 0.08). That puts a lasting part of 0.23 sacks and 0.16
     interceptions a game at most, and none in its points. From one season to the next its
     points beyond the engine go together at 0.15 (± 0.08, 160 defences), under 2 standard
     errors. What lasts about a defence is in its line and the habits the engine plays
     already: how often the offences it faces pass and how its runs stop (phase 2 steps 6 and
     8).
   - **Against a position.** Each real game's targets, yards and points to each position,
     against what the offence's players had in its other games that season (their shares of
     targets, their position's yards a target, their own points), by defence and half-season
     as above. Running backs' targets last (r = 0.31 ± 0.07, a lasting part of 0.53 targets a
     game), and so do wide receivers' yards a target (0.21 ± 0.08: 8.4 yards a game for the
     position) and with them their points against the team's (0.21 ± 0.07: 2.0 points a game
     for the position). Tight ends' don't (targets 0.08, points against the team's −0.01), nor
     running backs' points against the team's (0.07). How the dropbacks against a defence end
     lasts too, beyond each offence's own rates: thrown at or behind the line r = 0.35 ± 0.07
     (a lasting 0.65 a game of 7.2), short 0.21, deep 0.20 (0.37 of 3.8), sacks 0.22 (0.29 of
     2.4) and scrambles 0.00. Running backs get most of the throws at or behind the line (62%
     of them) and few deep, but the depth the offences threw to explains only about a quarter
     of running backs' extra targets (beyond shares and depth r = 0.27, a lasting 0.47 a
     game). These are worth up to about 2 points a game to a position and under a point to
     each of its players, and phase 4 sets each player's mean from props and projections,
     which price the matchup; so the layer doesn't play them.
   - **Sacks on the day.** Beyond the engine's mean of the same game, a real offence's sacks
     spread with an sd of 1.69 (taking out the mean's own noise) against the replays' 1.56,
     the points it scores 8.9 against 8.6, and its dropbacks 8.2 against 7.4; its
     interceptions and fumbles spread as the replays' do. Its sacks go with its points as the
     replays' do (−0.27 against −0.26), and the two offences' sacks in a game go their own
     ways (−0.04 and −0.04): the swing is each offence's, its protection and its passer on the
     day. So each offence's sack habit now moves by a draw of its own each game, centred at
     the league's rate so that its sacks over games stay its habit's (`models.logit_centre`,
     as for the tempo draws of phase 2 step 12). It is drawn after the line has set the
     offence's edge, so a game it is sacked more in is one it scores less in. Sized on seed 0
     of the same games, before the fix below:

     | An offence's game | Real | Step 5 | sd 0.25 | sd 0.30 | sd 0.35 |
     |-------------------|-----:|-------:|--------:|--------:|--------:|
     | Sacks: variance | 3.06 | 2.65 | 2.99 | 3.03 | 3.24 |
     | – none | 12.2% | 11.1% | 12.9% | 12.9% | 14.0% |
     | – 7 or more | 2.4% | 1.5% | 1.9% | 2.2% | 2.5% |
     | – with points allowed (correlation) | −0.338 | −0.298 | −0.329 | −0.314 | −0.344 |
     | The defence's DraftKings points: sd | 5.62 | 5.37 | 5.41 | 5.46 | 5.56 |
     | – 20 or more | 2.7% | 2.1% | 2.1% | 2.5% | 2.3% |

     0.30 brings the variance to real's with the tail of 7 or more near it, where 0.35
     overshoots the games with none. Passed in as a habit shift instead (as `replay`'s shifts,
     which the QualityMap prices with the rest of each game's habits), a swing of 0.30 spread
     the sacks as much (variance 3.07, 7 or more in 2.5% of games) but left their link with
     the points allowed where it was (−0.299): the map gave the offence back the edge to score
     its line.
   - **The change.**
     - `models.SACK_GAME_SD` (0.30) and `SACK_RATE` (0.065, the league's sacks a dropback in
       2021–26, where the draw is centred).
     - `GameModel.sack_game_sd`, which `fit` sets (0 in models saved before, which play
       without the draw).
     - `engine._simulate` draws it for each offence and game after laying out the habits of
       its dropbacks' endings, and adds it to the sack habit in every situation.
     - `models.late_situation` counts the clock in whole seconds, as the play-by-play does and
       as `urgent_state` has since phase 2 step 16. The engine keeps fractions of a second, so
       a fourth-quarter snap with 300.4 seconds left was drawn as one before the last five
       minutes while its log shows 5:00, and `run_ranks`, reading the log back, looked for its
       run in the last five minutes' pool. When the draw changed the games' random paths, two
       runs in a test's 600 games landed there with no real runs of their look in that pool,
       and their strength came out empty. Each play is now drawn from the pool its log puts it
       in. The fix changes every game's random path, so step 6's figures are from the engine
       with it, but for the sizing above.
   - **Results** (as at step 1; real / step 5 / step 6, four seeds each, where step 5's record
     above has two):

     | DraftKings points | Mean | sd | 90th percentile | 99th percentile |
     |-------------------|-----:|---:|----------------:|----------------:|
     | Quarterback | 17.30 / 16.73 / 16.72 | 8.51 / 7.99 / 8.01 | 28.6 / 27.5 / 27.7 | 39.6 / 38.1 / 37.8 |
     | Running back 1 | 14.71 / 14.27 / 14.13 | 9.06 / 8.88 / 8.75 | 27.2 / 26.6 / 26.3 | 41.2 / 40.7 / 40.6 |
     | Running back 2 | 6.20 / 6.22 / 6.17 | 6.09 / 5.81 / 5.76 | 14.3 / 13.8 / 14.0 | 27.2 / 26.7 / 25.9 |
     | Wide receiver 1 | 14.54 / 14.25 / 14.19 | 9.50 / 9.35 / 9.41 | 27.9 / 27.7 / 27.6 | 42.5 / 41.7 / 42.0 |
     | Wide receiver 2 | 9.51 / 9.09 / 9.08 | 7.72 / 7.48 / 7.48 | 20.0 / 19.1 / 19.1 | 34.3 / 33.7 / 33.6 |
     | Wide receiver 3 | 5.76 / 5.48 / 5.48 | 6.00 / 5.69 / 5.69 | 13.9 / 13.1 / 13.2 | 26.4 / 25.5 / 25.5 |
     | Tight end 1 | 8.68 / 8.58 / 8.52 | 7.02 / 7.00 / 7.01 | 17.9 / 17.8 / 17.8 | 30.6 / 31.7 / 31.9 |
     | Defence | 6.33 / 6.33 / 6.39 | 5.61 / 5.36 / 5.48 | 14.0 / 13.8 / 14.0 | 22.0 / 22.5 / 22.3 |

     | Correlation of DraftKings points | Real (± sd) | Step 5 | Step 6 |
     |----------------------------------|------------:|-------:|-------:|
     | Quarterback with running back 1 | +0.110 ± 0.016 | +0.081 | +0.095 |
     | – with wide receiver 2 | +0.358 ± 0.018 | +0.325 | +0.318 |
     | – with the defence | −0.061 ± 0.021 | −0.035 | −0.031 |
     | Running back 1 with tight end 1 | −0.012 ± 0.017 | −0.041 | −0.025 |
     | – with the defence | +0.065 ± 0.017 | +0.063 | +0.062 |
     | Wide receiver 1 with wide receiver 2 | +0.079 ± 0.019 | +0.014 | +0.019 |
     | – with the defence | −0.015 ± 0.019 | −0.055 | −0.064 |
     | Quarterback with the other team's quarterback | +0.179 ± 0.028 | +0.135 | +0.111 |
     | – with their running back 1 | +0.048 ± 0.019 | +0.007 | 0.000 |
     | – with their defence | −0.436 ± 0.014 | −0.438 | −0.450 |
     | Running back 1 with the other team's running back 1 | −0.066 ± 0.024 | −0.054 | −0.078 |
     | – with their defence | −0.293 ± 0.015 | −0.279 | −0.276 |
     | Wide receiver 1 with the other team's wide receiver 1 | +0.090 ± 0.028 | +0.033 | +0.029 |
     | – with their defence | −0.201 ± 0.017 | −0.162 | −0.162 |
     | Defence with the other defence | −0.212 ± 0.020 | −0.186 | −0.182 |

     These are the correlations that moved by 0.01 or more (five), those that miss real by
     more than 2 sd, and the defences'. Seven miss by more than 2 sd, where step 5 missed in
     five over the same four seeds and the run of these seeds before the fix below in four:
     which ones cross the line moves with the random numbers, two seeds' runs differing by
     0.017 on average. The new ones are the quarterback with the second wide receiver (2.2 sd)
     and with the other quarterback (2.5). The moves that came in both runs are what each
     team's sacks on the day would do. A first running back goes with its quarterback (+0.014;
     +0.017 in the run before the fix) and its first tight end (+0.015; +0.021) more, toward
     real, as each game's sacks move the whole offence's points together; the two first
     running backs go apart more (−0.024; −0.023), since a sacked offence trails and the other
     side runs; and the quarterback goes against the other defence more (−0.013; −0.016;
     below). The quarterback with the other quarterback fell 0.024 here and 0.004 in the run
     before the fix. The defences' points spread more (sd 5.48 against 5.36) and average 6.39
     (6.33 at step 5 and in real games). First running backs' fell 0.14 (2.1 of their four
     seeds' standard errors; 1.1 in the run before the fix) and spread a little less (8.75
     against 8.88); the other roles' means, spreads and percentiles moved within 1.8 of
     theirs. Quarterbacks scored under 5 points in 5.3% of games (step 5 5.2%; real 6.0%) and
     30 or more in 6.4% (6.1%; real 7.5%).
   - **Where the misses come from.**
     - **The defence's spread.** Its variance is 30.4 against real ones' 31.5 (step 5 28.9).
       The draw closed the part from the sacks' own spread and some of their link with the
       points allowed (their covariance with the points-allowed tier is 1.35; real 1.54, step
       5 1.22). What's left is mostly how the takeaways go with the points allowed: real
       interceptions go with fewer of them at −0.25 and fumbles at −0.16, the engine's at
       −0.20 and −0.13 (their points' covariance with the tier 1.30 against 1.66). A day when
       an offence's passing goes badly, with more interceptions and fewer yards a pass, would
       do that (gap 6).
     - **The first wide receiver with both defences.** In step 6's games real ones' points go
       with their own defence's sacks (+0.054) and with the other offence's dropbacks
       (+0.090), the engine's barely (+0.005 and +0.013), and against the other defence's
       takeaways (−0.047 against −0.008). A quarterback's, first running back's and second
       wide receiver's points go with the other offence's dropbacks more in real games too
       (+0.159 against +0.111, +0.122 against +0.091 and +0.083 against +0.020); a first tight
       end's go with them in neither (+0.002 and +0.008). A real offence's dropbacks spread
       more (sd 8.5 against 7.7) and go with the other side's points more (+0.30 against
       +0.26): how much a team passes, and how well, is gap 6.
     - **The quarterback with the other defence.** It moved by −0.013 (2.5 times its paired
       standard error), the way more sacks would. On seed 0 a sack goes with 0.91 points fewer
       for the passer, where real ones cost 0.89 (step 5 0.83), and beyond the sacks the two
       go together as real ones do (−0.420 against −0.412).
   - **Speed, tests and `check`.**
     - The draw is two normal draws a game and costs nothing measurable.
     - `check` AUCs (five seeds): games 0.576 to 0.628 (phase 2 step 16 0.579 to 0.645),
       drives 0.569 to 0.578 (0.568 to 0.579), plays 0.604 to 0.608 (0.594 to 0.606). Its
       2025–26 games' sacks, both teams', now spread with an sd of 2.32 to 2.40 a game (step
       16 2.12 to 2.26; real 2.41), at 4.65 to 4.81 a game (4.62 to 4.77; real 4.76) and 0.061
       to 0.065 a dropback (0.060 to 0.064; real 0.062).
     - `tests/test_scrimmage.py` adds that the fitted model plays `SACK_GAME_SD`, and that
       with a larger draw an offence's sacks spread more from game to game while the share of
       its dropbacks that end in a sack holds; `test_late_play_buckets` adds that the late
       windows count whole seconds, and `test_run_strength_is_read_back_from_simulated_games`
       finds every run's pool again. The full suite passes (212 tests).
   - **What's left.** A defence's takeaways go with the points it allows less than real ones'
     do, and the engine's weakest offences score over their lines (gap 5), so the defences
     facing them score less than real ones. A defence's record against running backs' targets
     and wide receivers' yards lasts and isn't played, nor how the dropbacks against it end
     beyond its pass habit: worth a few tenths of a point a game to a player, which phase 4's
     means carry. The first wide receiver's links with both defences and the passing roles'
     with the other offence's dropbacks are a team's passing (gap 6). With this step phase 3
     is done: around their means players' points spread nearly as real ones' do (sd within
     0.35 of real for every role but the quarterback, 8.01 against 8.51), and 19 of the 26
     correlations are within 2 sd of real (22 in the run before the fix). What's left is gap 6
     and phase 4's means.

### Phase 4: markets and projections (done; step 5 waits for a props key)

Phase 3 made players' points spread and move together as real ones' do; this phase sets where
each player's points are centred. A slate gives every player a projection (ETR's mean, floor
and ceiling) and every game a line. Scrimmage has to play a slate's games with its players,
centre each player's points on their projection and spread them to their floor and ceiling,
with each team's points kept on its line (the spread and total set team strength already).

Measured with the walk-forward test (`ffsim walkforward`) that the other simulators are judged
by, with Scrimmage added as an engine (step 1). ETR's projections are on hand for five weeks
only (weeks 10 to 14 of 2026; step 4), so past weeks are rebuilt as slates from earlier games only
(`history.py`): each player's projection is their recency-weighted average, pulled toward their
position's usual game when they have few games behind them and moved with their team's implied
total; their floor and ceiling are how far such projections missed in the three seasons before.
Every regular-season week from 2023 to the last one played (week 13 of 2026 for steps 1 to 3)
is simulated by each engine, Scrimmage with each team's habits and each player's shares from games
before the week and a game model fitted on the four seasons before (2023 is the first season
whose four include one with play-action charted, which starts in 2022), and compared with what
happened:

- each player's real points against their simulated range: how often they land below the 10th
  percentile, below the median, above the 90th and above the 99th (ideally 10%, 50%, 10% and
  1%), and the CRPS (an average miss that also rewards a sharp range), by position;
- how 17 pairs of roles move together (a quarterback and his receivers, the two quarterbacks, a
  back and the other defence...), simulated against real across games;
- stacks of a quarterback and his receivers, with and without a bring-back, against their
  simulated ranges;
- each game's simulated chance of a win against its moneyline's, the bookmaker's margin taken
  out: a check on how widely margins spread around the spread.

The default and hybrid simulators centre every player on their projection by construction, so
until step 2 Scrimmage's misses include its own averages; from step 2 all three are centred
alike and differ in spread and links.

The phase has five steps, fixed now. A step is added only if the measure shows a miss that
clearly changes players' DraftKings points; anything else goes to the known gaps.

1. **Past weeks as slates, and the measure.** Done. Scrimmage plays a past week as a slate,
   from what was known before the week only, and is the walk-forward test's third engine. Over
   every regular-season game from 2023 to week 13 of 2026 (67 weeks, 1,009 games, 20,908
   player-games) its ranges score better than the other two simulators' at every position
   and in each season (CRPS 3.26 against the default's 3.36 and the hybrid's 3.34), though
   they are centred on its own averages, not on the projections. Those averages predict real
   points better than the walk-forward's projections at every position but defences (rms miss
   6.42 against 6.55, correlation with real 0.643 against 0.623), and give each team's regulars
   what real teams give them where the projections fall short; a mix of the two does better
   than either (6.39). Its ranges are a little narrow: real points land above its 90th
   percentile 12.1% of the time (the default's 9.7%, the hybrid's 10.2%). Its pairs of players
   move together most nearly as real ones do (2 of the 17 pairs more than two standard errors
   off, against 4 and 12), its stacks score best (CRPS 9.86 against 10.23 and 10.21), and its
   chance of a home win is the moneyline's (0.544 against 0.546 on average, Brier score 0.210
   for both).
   - **The change.**
     - `scrimmage/slates.py` plays a slate's week (Slates, under What the engine does now).
       `Season` holds a season: the game model fitted on the four seasons before and its
       QualityMap, the players' games, the weekly rosters and the injury reports. `play(week,
       slate, n)` plays each of the week's games n times with its line, four games at a time
       with the player layer, and returns each slate player's DraftKings points in each (a
       defence's from the engine's box score) and a row for each game: its line, the simulated
       points, the simulated chance of a home win and the moneyline's with the bookmaker's
       margin taken out. Every slate player was found in the week's games.
     - Each player's lifts (phase 3 steps 2 and 4) are fitted on the plays before the week, as
       in the players measure, with the week's players added: their game has no plays yet, so
       each gets their role's lifts and, where players have their own, theirs from their
       earlier games that season with the team.
     - `roles.assign_roles` takes each team's starting quarterback (`starts`), who is its
       passer even with fewer dropbacks behind him than another.
     - `ffsim walkforward --engines default hybrid scrimmage` plays Scrimmage beside the other
       two (`ffsim/walkforward.py`). Each player's row gains the engine's simulated mean and
       sd, each game's row is kept (`games.csv`), and the report adds the moneyline check:
       games grouped by the moneyline's chance of a home win, with the simulated chance, how
       often the home side won (a tie counting half), each side's simulated points over its
       implied total, and both Brier scores. The play-by-play is now loaded from the earliest
       season any engine needs: 2026's hybrid profile needs 2016, which was left out.
     - nflverse's 2016–2020 play-by-play, weekly rosters, participation and snap counts were
       fetched again, and its injury reports for 2016–2026.
   - **Two choices, measured.**
     - **How far back.** Predicting each player's targets and designed carries in each
       2023–25 game they played from their earlier games since 2020, with one game of their
       position's usual added, the rms miss by the number of games after which a game counts
       half as much:

       | Half-life (games) | 2 | 3 | 4 | 6 | 8 | 12 | None |
       |-------------------|--:|--:|--:|--:|--:|---:|-----:|
       | Targets | 2.107 | 2.062 | 2.047 | 2.047 | 2.057 | 2.081 | 2.193 |
       | Designed carries | 2.441 | 2.393 | 2.383 | 2.397 | 2.420 | 2.461 | 2.617 |

       Four games is best for both.
     - **Who plays.** With their position's usual counted as one more game as recent as their
       latest, every player on a roster got a little of the ball, those who don't play
       included: on 2023's weeks 5, 9 and 14, first running backs got 0.50 of their teams'
       designed carries against 0.59 in the real games. Counting the usual as a game before
       all of theirs, and scaling each player by their chance of playing, puts it at 0.55.
       First wide receivers then get 0.242 of the targets (real 0.236), first tight ends 0.139
       (0.162), quarterbacks 0.053 of the designed carries (0.049), and the players below the
       named roles 0.19 of the targets (0.18) and 0.12 of the carries (0.09); 1.5% of the
       targets and 3.6% of the carries go to players who then don't play. The rest is roles
       that change from one week to the next, which earlier games can't know and projections
       can (step 2).
   - **Results** (3,000 simulations a week; the default and hybrid simulators centred on the
     walk-forward's projections, Scrimmage on its own averages). Scrimmage's habits, shares,
     lifts and game model come from earlier games only, but its constants (swings, exits,
     priors) were sized in phases 1b to 3 on replays of 2021–26 games, these weeks among them:
     a small leak in its favour.

     | Each player's real points | Default | Hybrid | Scrimmage |
     |---------------------------|--------:|-------:|----------:|
     | CRPS, all 20,908 | 3.360 | 3.342 | 3.260 |
     | – quarterbacks (1,948) | 4.60 | 4.55 | 4.41 |
     | – running backs (5,068) | 3.40 | 3.38 | 3.23 |
     | – wide receivers (7,989) | 3.46 | 3.44 | 3.38 |
     | – tight ends (3,923) | 2.70 | 2.69 | 2.65 |
     | – defences (1,980) | 2.94 | 2.93 | 2.92 |
     | – 2023, 2024, 2025, 2026 | 3.34, 3.37, 3.34, 3.39 | 3.33, 3.35, 3.33, 3.38 | 3.25, 3.27, 3.24, 3.28 |
     | Below the 10th percentile (ideally 10%) | 8.7% | 8.8% | 8.7% |
     | Below the median (50%) | 43.5% | 47.0% | 48.4% |
     | Above the 90th percentile (10%) | 9.7% | 10.2% | 12.1% |
     | Above the 99th percentile (1%) | 1.93% | 1.08% | 1.48% |
     | Simulated sd over the real miss | 1.016 | 1.011 | 0.964 |

     The last line is the root of the mean simulated variance over the rms of real points less
     the simulated mean: 1 when the ranges are as wide as the misses (Scrimmage's quarterbacks
     0.936, running backs 0.967, wide receivers 0.962, tight ends 0.975, defences 0.995).

     | A player's average | Real | Projection | Scrimmage | rms miss | Correlation with real |
     |--------------------|-----:|-----------:|----------:|---------:|----------------------:|
     | Quarterbacks | 17.30 | 17.01 | 16.77 | 8.06 / 7.84 | 0.314 / 0.370 |
     | Running backs | 8.64 | 8.37 | 8.49 | 6.72 / 6.49 | 0.627 / 0.659 |
     | Wide receivers | 8.06 | 7.97 | 7.85 | 6.85 / 6.75 | 0.566 / 0.584 |
     | Tight ends | 6.12 | 5.99 | 5.70 | 5.32 / 5.25 | 0.533 / 0.562 |
     | Defences | 6.26 | 6.50 | 6.50 | 5.36 / 5.36 | 0.316 / 0.315 |
     | All | 8.53 | 8.40 | 8.31 | 6.55 / 6.42 | 0.623 / 0.643 |

     The rms miss and correlation are the projection's and Scrimmage's. By role, ranked by the
     projection:

     | A player's average | Real | Projection | Scrimmage |
     |--------------------|-----:|-----------:|----------:|
     | Running back 1 | 14.77 | 13.63 | 14.59 |
     | Running back 2 | 6.16 | 6.32 | 6.15 |
     | Running back 3 | 2.90 | 3.35 | 2.61 |
     | Wide receiver 1 | 14.26 | 13.96 | 14.26 |
     | Wide receiver 2 | 9.76 | 9.33 | 9.51 |
     | Wide receiver 3 | 5.87 | 5.85 | 5.65 |
     | Wide receiver 4 | 3.63 | 3.85 | 3.24 |
     | Tight end 1 | 9.03 | 8.59 | 8.96 |
     | Tight end 2 | 3.76 | 4.00 | 3.17 |
     | Tight end 3 | 2.68 | 2.66 | 1.66 |

     A mix of the two averages, w of Scrimmage's and the rest the projection's, misses by (rms):

     | w | 0 | 0.2 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 1 |
     |---|--:|----:|----:|----:|----:|----:|----:|--:|
     | All | 6.552 | 6.471 | 6.416 | 6.399 | 6.390 | 6.387 | 6.391 | 6.420 |

     It is best at 0.8 for quarterbacks (7.823), 0.7 to 0.8 for running backs (6.457), 0.6 for
     wide receivers (6.703) and tight ends (5.206), and 0.4 to 0.5 for defences (5.351).

     | Correlation of each pair's misses | Scrimmage: real (± 2 se) / simulated | Default | Hybrid |
     |-----------------------------------|-------------------------------------:|--------:|-------:|
     | Quarterback with wide receiver 1 | +0.343 ± 0.040 / +0.352 | +0.331 / +0.393\* | +0.334 / +0.398\* |
     | – with wide receiver 2 | +0.319 ± 0.041 / +0.270\* | +0.334 / +0.344 | +0.331 / +0.345 |
     | – with tight end 1 | +0.265 ± 0.043 / +0.249 | +0.256 / +0.279 | +0.239 / +0.374\* |
     | – with running back 1 | +0.093 ± 0.045 / +0.092 | +0.118 / +0.074 | +0.112 / +0.089 |
     | Wide receiver 1 with wide receiver 2 | −0.011 ± 0.046 / −0.038 | +0.029 / +0.025 | +0.025 / −0.017 |
     | – with tight end 1 | +0.009 ± 0.046 / −0.033 | +0.023 / −0.001 | +0.022 / +0.095\* |
     | Running back 1 with wide receiver 1 | −0.031 ± 0.045 / −0.026 | +0.011 / +0.019 | +0.008 / +0.008 |
     | – with running back 2 | −0.132 ± 0.046 / −0.095 | −0.032 / −0.079 | −0.027 / +0.062\* |
     | Quarterback with the defence | −0.111 ± 0.045 / −0.053\* | −0.097 / −0.146\* | −0.098 / −0.168\* |
     | Running back 1 with the defence | +0.056 ± 0.045 / +0.082 | +0.052 / +0.057 | +0.048 / +0.109\* |
     | Quarterback with the other team's quarterback | +0.184 ± 0.044 / +0.149 | +0.152 / +0.191 | +0.156 / +0.328\* |
     | – with their wide receiver 1 | +0.076 ± 0.045 / +0.077 | +0.059 / +0.113\* | +0.062 / +0.144\* |
     | Wide receiver 1 with the other team's wide receiver 1 | +0.052 ± 0.045 / +0.032 | +0.032 / +0.074 | +0.035 / +0.130\* |
     | Running back 1 with the other team's running back 1 | −0.067 ± 0.045 / −0.080 | −0.062 / −0.091 | −0.076 / +0.161\* |
     | Quarterback with the other defence | −0.428 ± 0.037 / −0.415 | −0.415 / −0.293\* | −0.417 / −0.295\* |
     | Running back 1 with the other defence | −0.262 ± 0.042 / −0.280 | −0.259 / −0.237 | −0.251 / −0.198\* |
     | Wide receiver 1 with the other defence | −0.160 ± 0.044 / −0.118 | −0.163 / −0.191 | −0.162 / −0.206 |

     A miss is a player's real points less the engine's simulated mean, over its simulated sd,
     so the real figures differ a little between engines (each engine's standard errors are
     about Scrimmage's). \* More than two standard errors from real. Over the 17 pairs the
     simulated figures are 0.024 from real on average (the default's 0.036, the hybrid's
     0.081).

     | Stacks (13 kinds, 23,834 stack-games) | Default | Hybrid | Scrimmage |
     |---------------------------------------|--------:|-------:|----------:|
     | CRPS | 10.23 | 10.21 | 9.86 |
     | Below the 10th percentile (10%) | 7.4% | 7.5% | 10.3% |
     | Below the median (50%) | 46.3% | 46.3% | 48.7% |
     | Above the 90th percentile (10%) | 10.9% | 11.1% | 12.0% |
     | Above the 99th percentile (1%) | 1.44% | 1.34% | 1.42% |
     | With a bring-back (2 kinds): CRPS | 10.63 | 10.62 | 10.48 |
     | – above the 90th percentile | 9.8% | 10.4% | 11.4% |

     | The moneyline's chance of a home win | Games | Moneyline | Scrimmage | Home won | Brier: moneyline / Scrimmage |
     |--------------------------------------|------:|----------:|----------:|---------:|-----------------------------:|
     | Up to 0.25 | 55 | 0.200 | 0.240 | 0.236 | 0.174 / 0.177 |
     | 0.25 to 0.40 | 184 | 0.332 | 0.350 | 0.285 | 0.204 / 0.208 |
     | 0.40 to 0.50 | 173 | 0.444 | 0.430 | 0.393 | 0.239 / 0.240 |
     | 0.50 to 0.60 | 182 | 0.560 | 0.576 | 0.604 | 0.239 / 0.238 |
     | 0.60 to 0.75 | 263 | 0.670 | 0.653 | 0.690 | 0.211 / 0.209 |
     | Over 0.75 | 152 | 0.817 | 0.789 | 0.783 | 0.161 / 0.160 |
     | All | 1,009 | 0.546 | 0.544 | 0.539 | 0.210 / 0.210 |

     Simulated, a game's home margin averages 0.05 points under its spread and its total 0.06
     under its line (real games: 0.40 over the spread and 1.08 over the total).
   - **Where the misses come from.**
     - **Narrow ranges.** Phase 3 sized players' swings around shares known from the season's
       other games, later ones included; a slate knows only the earlier ones, so real points
       also miss by how far a player's share has moved since. The default and hybrid
       simulators' ranges come from their projections' past misses, which include that.
       Scrimmage's real misses have a variance 2.9 points² more than its ranges' (41.2 against
       38.3), about 1.7 points of sd. Quarterbacks' are the narrowest (0.936), as in phase 3.
     - **Tight ends' ranges sit low.** Real tight ends' points fall below their 10th
       percentile 5.7% of the time and above their 90th 13.5%. Scrimmage gives second and
       third tight ends too little (above), so their ranges put more games at 0 than real
       ones, and a real 0 lands above the 10th percentile (a tie counts half).
     - **Averages.** Scrimmage shares out each team's ball, so its regulars get what real ones
       do: first running backs 14.59 points a game against 14.77 real, first wide receivers
       14.26 (14.26), first tight ends 8.96 (9.03), where the projections, each player pulled
       toward their position's usual game, have 13.63, 13.96 and 8.59. Their teammates below
       the first running back, first two wide receivers and first tight end get too little:
       3.93 a game against 4.27 real (92%), third running backs, fourth wide receivers and
       second and third tight ends 0.3 to 1.0 points short. Quarterbacks are 0.53 short (16.77
       against 17.30), as in the players measure since phase 3 step 5 (16.72 against 17.30
       after step 6). A team's slate players score 81.2 a game in Scrimmage against 83.8 real
       (the projections 82.2); real games in 2023–26 also went over their totals by a point.
     - **Two pairs.** Scrimmage's quarterback goes with his second wide receiver less than real
       ones do (+0.27 against +0.32), and against his own defence less (−0.05 against −0.11).
       Both are misses around Scrimmage's own averages, which step 2 replaces.
     - **Lopsided games.** Where the moneyline gives the favourite more than 75%, Scrimmage
       gives the underdog 3 to 4 points of chance more (0.240 against 0.200 at home, 0.211
       against 0.183 away): its underdogs score 0.2 to 0.4 points over their implied totals,
       as the engine's weakest offences score over their lines (gap 5). Real underdogs in
       those games won as often as Scrimmage's (0.236 and 0.217), but there are only 207.
   - **Speed and tests.**
     - A season takes 33 to 47 minutes with the three engines at 3,000 simulations, four
       seasons side by side on four cores: about 3 minutes before the first week (the game
       model's fit took 27 to 38 seconds of it), then 2 to 2¾ minutes a week. Peak memory 1.4
       GB a season.
     - `tests/test_slates.py`: the moneylines' chance with the margin taken out; each earlier
       game's weight, with the position's usual as a game before all of them; the chance of
       playing; on a model fitted on 2024, a 2025 week's players are its active roster's less
       those Out or Doubtful; changing anything from the week or after leaves them as they
       were; the slate's starting quarterback throws; a regular who is out leaves his targets
       to his position's other players; and a week plays with its slate (each slate player's
       points, the games' rows, a quarterback against the other defence, home points near
       their implied total). `tests/test_history.py` adds the moneyline check and each
       engine's simulated mean. The full suite passes (221 tests).
   - **What's left.** Scrimmage's averages are its own; step 2 centres each player on their
     projection, as planned, and its measure shows what that costs on the walk-forward's
     projections, which a mix with Scrimmage's own beats. Its ranges are about 4% narrow (6%
     for quarterbacks): step 3 fits each player's floor and ceiling. The two pairs and the
     lopsided games go to the known gaps if they last through steps 2 and 3.
2. **Each player's average on their projection.** Done. Before Scrimmage plays a slate's week,
   four rounds of simulated games move each back's, receiver's and tight end's share of their
   team's ball toward what their projection asks, each team's points left on its line; after
   the week is played, each player's points are scaled to their projection. Over every week
   from 2023 to week 13 of 2026 the shares take the median gap between a player's simulated
   average and their projection, within their team, from about 0.2 (log; 0.27 for tight ends)
   to 0.03, and the scaling closes the rest: how far each team's projections are from its line
   (0.13, sd, on the walk-forward's projections). With all three simulators centred on the
   same projections, Scrimmage's ranges still score best at every position but defences and in
   each season (CRPS 3.328 against the default's 3.360 and the hybrid's 3.342), by less than
   on its own averages (3.260): the walk-forward's projections miss real points by more (rms
   6.552 against 6.423), mostly in each team's total, which Scrimmage's games, played to the
   line, predict better (a team's backs, receivers and tight ends: rms miss 17.0 points
   against 19.3). Centred, its ranges are a little narrow (sd 0.972 of the real miss;
   quarterbacks 0.931), its stacks' more so (13.3% of real stacks above their 90th
   percentile), and 5 of its 17 pairs are more than two standard errors off (2 in step 1):
   real teammates' misses now share their team's miss around its projections. On ETR's 6
   December slate, ETR's team totals are within 5% (sd) of Scrimmage's and its players'
   shares of them correlate 0.97 with Scrimmage's own, so centring on ETR moves Scrimmage far
   less than centring on these projections does.
   - **The change.**
     - `Season.play` with a slate that has projections (a `mean` column; `centre` chooses)
       fits each slate player's shares to their projection before it plays the week
       (`Season.fit`) and centres their points on it after (`Season.centre_points`).
     - The fit plays the week's games 500 times, four rounds over. After each round a back's,
       receiver's or tight end's targets and designed carries a game are multiplied by their
       gap (their projection over their simulated average) over their team's (its backs',
       receivers' and tight ends' projections over their simulated points), to the power 0.7
       and by at most 5 either way. A team's points stay where its line puts them; only its
       ball moves between its players. The starting quarterback's designed runs move by his
       own gap to the power 0.3 (most of his points are his receivers'). A back, receiver or
       tight end the earlier games give no ball starts from a quarter of their position's
       usual.
     - After the week is played, each player's points are multiplied by their projection over
       their simulated average (by 4 at most), and a defence's moved by the difference and
       held at DraftKings' least (−4). Each simulated game keeps its order, so links between
       players hold.
     - `ffsim walkforward` writes `fit.csv`: each slate player's projection, Scrimmage's
       average before the fit (`start`) and after it (`own`), and the scale or move.
   - **How many rounds.** On 2025's week 5 and 2024's week 12, the median gap within the team
     (|log|, on 1,000 fresh plays of each game) after each round:

     | Rounds | 0 | 1 | 2 | 3 | 4 | 5 |
     |--------|--:|--:|--:|--:|--:|--:|
     | Running backs | 0.188 / 0.155 | 0.089 / 0.076 | 0.057 / 0.049 | 0.046 / 0.044 | 0.036 / 0.030 | 0.033 / 0.022 |
     | Wide receivers | 0.223 / 0.160 | 0.091 / 0.075 | 0.042 / 0.043 | 0.039 / 0.035 | 0.030 / 0.031 | 0.030 / 0.024 |
     | Tight ends | 0.271 / 0.245 | 0.098 / 0.086 | 0.044 / 0.057 | 0.038 / 0.033 | 0.035 / 0.031 | 0.040 / 0.023 |

     At 1,000 plays a player's simulated average is itself uncertain by about 3% (a median gap
     of about 0.02 is noise), so four rounds leave little more than noise, and a fifth costs
     another 500 plays of each game for less.
   - **How far shares get.** Over every week (23,497 slate players, those who then didn't play
     included), the median gap between a player's simulated average and their projection
     (|log|), before the fit and after it:

     | | Within the team | To the projection | Within 10% of it |
     |---|---:|---:|---:|
     | Running backs (5,608) | 0.191 → 0.032 | 0.209 → 0.092 | 26% → 52% |
     | Wide receivers (8,935) | 0.191 → 0.027 | 0.212 → 0.098 | 25% → 48% |
     | Tight ends (4,994) | 0.272 → 0.028 | 0.285 → 0.100 | 21% → 48% |
     | Quarterbacks (1,980) | | 0.097 → 0.094 | 49% → 50% |
     | Defences (1,980) | | 0.062 → 0.056 | 70% → 74% |

     What the shares leave is each team's gap, its backs', receivers' and tight ends'
     projections over their simulated points: sd 0.133 (log), 10th to 90th percentile −0.14
     to +0.18, and growing with the implied total (−0.02 at 17 or under, +0.06 over 29). The
     scaling closes it, with the quarterbacks' and defences' gaps: no player reached the cap of
     4, 1% were scaled by more than 1.5 or less than 0.67, and a defence moved by 0.55 points
     (sd).
   - **Results** (3,000 simulations a week; all three engines centred on the walk-forward's
     projections). The default and hybrid simulators' runs are step 1's, and so are the games,
     to the last decimal (the fit changes who gets the ball, not the game), and with them the
     moneyline check.

     | Each player's real points | Default | Hybrid | Scrimmage | Scrimmage, step 1 |
     |---------------------------|--------:|-------:|----------:|------------------:|
     | CRPS, all 20,908 | 3.360 | 3.342 | 3.328 | 3.260 |
     | – quarterbacks (1,948) | 4.604 | 4.547 | 4.541 | 4.412 |
     | – running backs (5,068) | 3.402 | 3.385 | 3.364 | 3.229 |
     | – wide receivers (7,989) | 3.457 | 3.443 | 3.427 | 3.382 |
     | – tight ends (3,923) | 2.704 | 2.693 | 2.676 | 2.649 |
     | – defences (1,980) | 2.936 | 2.928 | 2.933 | 2.923 |
     | – 2023, 2024, 2025, 2026 | 3.343, 3.371, 3.344, 3.391 | 3.325, 3.353, 3.326, 3.378 | 3.305, 3.339, 3.314, 3.365 | 3.254, 3.270, 3.240, 3.283 |
     | Below the 10th percentile (ideally 10%) | 8.7% | 8.8% | 8.8% | 8.7% |
     | Below the median (50%) | 43.5% | 47.0% | 49.5% | 48.4% |
     | Above the 90th percentile (10%) | 9.7% | 10.2% | 11.3% | 12.1% |
     | Above the 99th percentile (1%) | 1.93% | 1.08% | 1.54% | 1.48% |
     | Simulated sd over the real miss | 1.016 | 1.011 | 0.972 | 0.964 |

     Scrimmage's sd over the real miss by position: quarterbacks 0.931, running backs 0.951,
     wide receivers 0.983, tight ends 1.011, defences 0.995. Its quarterbacks' real points fall
     below their 10th percentile 12.0% of the time and above their 90th 13.5%, its running
     backs' 10.9% and 12.0%; its tight ends' ranges still sit low (5.8% and 10.7%).

     | Correlation of each pair's misses | Real (± 2 se) / Scrimmage | Step 1: real / Scrimmage |
     |-----------------------------------|--------------------------:|-------------------------:|
     | Quarterback with wide receiver 1 | +0.342 ± 0.040 / +0.341 | +0.343 / +0.352 |
     | – with wide receiver 2 | +0.327 ± 0.041 / +0.258\* | +0.319 / +0.270\* |
     | – with tight end 1 | +0.262 ± 0.043 / +0.239 | +0.265 / +0.249 |
     | – with running back 1 | +0.112 ± 0.045 / +0.087 | +0.093 / +0.092 |
     | Wide receiver 1 with wide receiver 2 | +0.027 ± 0.046 / −0.028\* | −0.011 / −0.038 |
     | – with tight end 1 | +0.022 ± 0.046 / −0.027\* | +0.009 / −0.033 |
     | Running back 1 with wide receiver 1 | +0.013 ± 0.045 / −0.020 | −0.031 / −0.026 |
     | – with running back 2 | −0.055 ± 0.047 / −0.088 | −0.132 / −0.095 |
     | Quarterback with the defence | −0.100 ± 0.045 / −0.051\* | −0.111 / −0.053\* |
     | Running back 1 with the defence | +0.055 ± 0.045 / +0.080 | +0.056 / +0.082 |
     | Quarterback with the other team's quarterback | +0.168 ± 0.044 / +0.148 | +0.184 / +0.149 |
     | – with their wide receiver 1 | +0.066 ± 0.045 / +0.074 | +0.076 / +0.077 |
     | Wide receiver 1 with the other team's wide receiver 1 | +0.038 ± 0.045 / +0.031 | +0.052 / +0.032 |
     | Running back 1 with the other team's running back 1 | −0.072 ± 0.045 / −0.074 | −0.067 / −0.080 |
     | Quarterback with the other defence | −0.415 ± 0.038 / −0.416 | −0.428 / −0.415 |
     | Running back 1 with the other defence | −0.251 ± 0.042 / −0.270 | −0.262 / −0.280 |
     | Wide receiver 1 with the other defence | −0.166 ± 0.044 / −0.116\* | −0.160 / −0.118 |

     \* More than two standard errors from real. Over the 17 pairs Scrimmage's figures are
     0.028 from real on average (0.024 in step 1); the default's and hybrid's are step 1's
     (0.036 and 0.081; 4 and 12 pairs off). Every engine's simulated mean is now the
     projection, so a miss is a player's real points less their projection, and teammates'
     misses share their team's miss around its projections: real correlations between
     teammates rose (wide receivers 1 and 2 from −0.011 to +0.027, running backs 1 and 2 from
     −0.132 to −0.055), while Scrimmage's simulated ones barely moved.

     | Stacks (13 kinds, 23,834 stack-games) | Default | Hybrid | Scrimmage | Scrimmage, step 1 |
     |---------------------------------------|--------:|-------:|----------:|------------------:|
     | CRPS | 10.23 | 10.21 | 10.21 | 9.86 |
     | Below the 10th percentile (10%) | 7.4% | 7.5% | 9.6% | 10.3% |
     | Below the median (50%) | 46.3% | 46.3% | 46.7% | 48.7% |
     | Above the 90th percentile (10%) | 10.9% | 11.1% | 13.3% | 12.0% |
     | Above the 99th percentile (1%) | 1.44% | 1.34% | 2.35% | 1.42% |
     | With a bring-back (2 kinds): CRPS | 10.63 | 10.62 | 10.62 | 10.48 |
     | – above the 90th percentile | 9.8% | 10.4% | 12.0% | 11.4% |
   - **What centring costs.** Against real points, the walk-forward's projections and
     Scrimmage's own averages before the fit and after it (shares fitted, each team's points
     on its line, not yet scaled):

     | | Projection | Scrimmage before the fit | After the fit |
     |---|---:|---:|---:|
     | A player's points, rms miss (20,908 who played) | 6.552 | 6.423 | 6.476 |
     | A team's backs, receivers and tight ends (1,980 team-weeks): rms miss | 19.29 | 17.02 | |
     | – over real, on average | +3.08 | +0.84 | |
     | – correlation with real | 0.331 | 0.445 | |
     | A player's share of their team's, rms miss | 0.0851 | 0.0831 | |

     A team's total counts every slate player, 0 for one who didn't play, as a slate must
     before the games (over those who played: 18.82 against 17.23). No mix of the two team
     totals beats Scrimmage's alone (three quarters Scrimmage's: 17.16). Per point of implied
     total, real teams' backs, receivers and tight ends score 2.10 more points, the
     projections' 2.30 and Scrimmage's 1.90: Scrimmage gives the lowest-total teams' too much
     (56.1 against 52.8 real at 17 or under), as its weakest offences score over their lines
     (gap 5). So on these projections the fitted shares cost a little (6.423 to 6.476) and
     scaling to the projections' team totals more (to 6.552), and Scrimmage's ranges, which
     hold the game's randomness only, are narrower than misses that now include the
     projection's own: most of all for stacks, whose players share their team's miss.
   - **ETR's 6 December slate.** The one week of ETR's projections on hand that has been
     played and is in the data (week 13 of 2026; the 13 December slate needs week 14's data,
     step 4). Its backs, receivers and tight ends who are in the walk-forward's slate too (204
     of 262; ETR projects the other 58 for 49 points in all, about 2 a team), against
     Scrimmage's own averages before the fit:

     | 22 teams | ETR | Walk-forward's projections |
     |----------|----:|---------------------------:|
     | A team's total over Scrimmage's (log): mean, sd | −0.017, 0.054 | −0.005, 0.128 |
     | A player's share of their team's: correlation with Scrimmage's | 0.967 | 0.939 |
     | – rms miss of the real share (Scrimmage's 0.0835) | 0.0835 | 0.0886 |

     Over the 232 players in both slates who played, quarterbacks and defences included, ETR's
     projections missed real points by 6.43 (rms), Scrimmage's own averages by 6.34 and the
     walk-forward's projections by 6.62; ETR's and Scrimmage's differ by less than the
     uncertainty of one week (0.08 against a standard error of 0.09). ETR's teams sit about
     where the line puts Scrimmage's, so centring on ETR scales teams little; what moves is
     each team's shares, where ETR's projections carry the week's news.
   - **Speed and tests.**
     - A week takes 3¾ to 5 minutes with the three engines at 3,000 simulations (median 4.4,
       against 2.4 in step 1): the fit plays each game 2,000 more times. A season takes 79 to
       83 minutes, four seasons side by side on four cores; peak memory 1.5 GB.
     - `tests/test_slates.py`: a player's points centred on their projection (scaled, the cap
       of 4, a defence moved and held at −4); a week's shares fitted to projections in which
       each team's first two wide receivers swap: their gaps more than halve, the first
       round's averages are the unfitted ones, home points stay near their implied total, and
       played with its projections each player's average is their projection. The full suite
       passes (223 tests).
   - **What's left.**
     - Step 3 fits each player's floor and ceiling. Centred on a projection, a player's real
       points also miss by the projection's own error, which Scrimmage's ranges, the game's
       randomness only, don't hold: quarterbacks' and running backs' ranges are narrow, and
       stacks' more so. ETR's floor and ceiling carry ETR's error player by player; step 3's
       measure includes the stacks and pairs, to show whether each team's share of the miss
       has to be drawn too.
     - How far to scale each team to its projections' total. On the walk-forward's projections
       the line does better than any mix of the two, but those projections know nothing of the
       week, and on its one week ETR's team totals are within 5% (sd) of Scrimmage's. Step 4
       sets it on ETR's slates as their weeks are played (a power on each team's gap, now 1).
     - The quarterback with his second wide receiver and with his own defence lasted this step;
       with the lopsided games, they go to the known gaps if they last through step 3.
3. **Floor and ceiling.** Done. ETR's floor and ceiling behave like the 10th and 90th
   percentiles (on the 15–29 November 2026 slates, 11% of real scores fell below the floor and
   8% above the ceiling; on 6 December, 7% and 11%). The plan was to fit each player's spread
   to them, in the engine (the size of their game-to-game swing in shares) or after it (their
   points mapped so their 10th and 90th percentiles land on the floor and ceiling, each
   simulated game keeping its order), or to leave the spread as the engine makes it. Over every
   week from 2023 to week 13 of 2026, on the walk-forward's floors and ceilings, the measure
   leaves it: every fit scores worse, after the engine by 0.011 to 0.036 in CRPS (± 0.002 at
   most) and in it by 0.020 (2024–25). Their ceilings make better 90th percentiles than
   Scrimmage's own (a quantile score 0.011 to 0.012 lower), but with each player's average held
   on their projection a longer top pulls the middle down (real points fall below the simulated
   median 45 to 47% of the time, against 49.5% as the engine makes it), and Scrimmage's own
   10th percentiles beat the floors. On ETR's 6 December slate ETR's floor-to-ceiling widths
   are about Scrimmage's own (median ratio 0.97 to 1.04 by position), and mapping to them
   changes nothing (CRPS 0.000 ± 0.012). What step 2 left in the stacks and pairs is drawn
   instead: each team's quarterback, backs, receivers and tight ends share a draw in each
   simulated game (lognormal, sd 0.10), each player's average kept, as part of a projection's
   miss is its team's. Players' ranges score the same (CRPS 3.328), 3 of the 17 pairs are more
   than two standard errors off instead of 5 (0.022 from real on average, from 0.028), and real
   stacks land above their 99th percentile 1.8% of the time (2.4%) and above their 90th 12.5%
   (13.3%).
   - **The change.**
     - `Season.play` with projections, once each player's points are centred (step 2),
       multiplies each team's quarterbacks', backs', receivers' and tight ends' points in each
       simulated game by one draw they share, lognormal with mean 1 and sd 0.10 (`TEAM_SD`,
       `Season.team_sd`), and scales each player's back onto their average (`team_draw`).
       Defences are left as they are. The draw is seeded by the week, so a week plays the same
       each time.
     - Each player's spread is left as the engine makes it; the swing fit below was taken out
       again.
   - **The measure.** Scrimmage's centred points for every week were saved (step 2's engine
     and seeds at 3,000 simulations, the same to the last decimal as step 2's walk-forward),
     each option applied to them, and the result scored as the walk-forward scores an engine.
     This step adds quantile scores of the 10th, 90th and 99th percentiles: the average
     "pinball" loss of each as a forecast of that percentile, lower being better (the
     walk-forward's floors and ceilings themselves, which the default simulator's 10th and 90th
     percentiles are fitted to, score 0.764 and 1.362). A standard error is that of the
     difference from step 2's, from how the difference varies across the 67 weeks. The default
     and hybrid simulators' rows are step 2's runs. The options:
     - **Map:** each player's points through a line with one slope below their median and one
       above, so their 10th and 90th percentiles land on the floor and ceiling and their mean
       stays on the projection (where their 10th percentile is their median, many games at 0,
       the median goes to the floor and only the part above it is stretched). **Map halfway:**
       the 10th and 90th percentiles moved half the way there. **Ceiling halfway:** the 90th
       only. **Width:** each player's points scaled about their mean so their 10th-to-90th
       width is the floor-to-ceiling one.
     - **In the engine:** each back's, receiver's and tight end's swing in shares (phase 3
       step 3) given a size of its own, fitted with their shares in step 2's four rounds: after
       each round, by their floor-to-ceiling width over their simulated 10th-to-90th one
       (centred on the projection), to the power 1.5, within 0.1 to 3 times their class's.
     - **Team draws** of sd 0.05 to 0.20, on their own and with the maps.
   - **In the engine.** On 2025's week 5 the swing fit takes the median gap between a back's,
     receiver's or tight end's floor-to-ceiling width and their simulated 10th-to-90th one
     from 0.07–0.11 (log; the floors and ceilings are the wider) to 0.01–0.02, but a width
     moves with the size of the swing to the power 0.11 only, so the swings end 1.3 to 1.5
     times their class's (median), 8 to 26% of them at the limit of 3. Quarterbacks and
     defences have no swing to size (gaps 0.06 and 0.03). Played on every week of 2024 and
     2025 (36 weeks, 11,240 player-games), it scores worse than the engine as it was: CRPS
     3.346 against 3.327 (+0.020 ± 0.002), between the map halfway and the full map after the
     engine (3.361 on these weeks), with its 90th percentiles better (quantile score 0.011
     lower, ± 0.004), its pairs further from real (0.052 on average against 0.044) and its
     stacks about the same (CRPS 10.125 against 10.133, ± 0.006). The swings ended 1.5 to 1.8
     times their class's (median), 15 to 25% at the limit.
   - **Results** (67 weeks, 20,908 player-games, 3,000 simulations a week):

     | Each player's real points | Default | Hybrid | Scrimmage, step 2 | Map | Map halfway | Width | Step 3 |
     |---------------------------|--------:|-------:|------------------:|----:|------------:|------:|-------:|
     | CRPS, all | 3.360 | 3.342 | 3.328 | 3.363 | 3.339 | 3.350 | 3.328 |
     | – over step 2's (± se) | | | | +0.036 ± 0.002 | +0.011 ± 0.001 | +0.022 ± 0.001 | −0.0002 ± 0.0002 |
     | – quarterbacks | 4.604 | 4.547 | 4.541 | 4.609 | 4.560 | 4.536 | 4.539 |
     | – running backs | 3.402 | 3.385 | 3.364 | 3.401 | 3.373 | 3.392 | 3.364 |
     | – wide receivers | 3.457 | 3.443 | 3.427 | 3.462 | 3.438 | 3.456 | 3.426 |
     | – tight ends | 2.704 | 2.693 | 2.676 | 2.711 | 2.691 | 2.699 | 2.676 |
     | – defences | 2.936 | 2.928 | 2.933 | 2.938 | 2.933 | 2.932 | 2.933 |
     | Below the 10th percentile (ideally 10%) | 8.7% | 8.8% | 8.8% | 7.0% | 8.4% | 7.7% | 8.7% |
     | Below the median (50%) | 43.5% | 47.0% | 49.5% | 45.3% | 46.2% | 46.8% | 49.2% |
     | Above the 90th percentile (10%) | 9.7% | 10.2% | 11.3% | 9.6% | 10.3% | 9.9% | 11.2% |
     | Above the 99th percentile (1%) | 1.93% | 1.08% | 1.54% | 0.89% | 1.04% | 0.98% | 1.37% |
     | Simulated sd over the real miss | 1.016 | 1.011 | 0.972 | 1.071 | 1.022 | 1.054 | 0.988 |
     | Quantile score, 10th percentile | | | 0.755 | 0.770 | 0.758 | 0.782 | 0.754 |
     | – 90th | | | 1.371 | 1.359 | 1.359 | 1.359 | 1.370 |
     | – 99th | | | 0.258 | 0.253 | 0.250 | 0.249 | 0.256 |

     The ceiling halfway scores as the map halfway does (CRPS 3.341, +0.013 ± 0.001; 90th
     percentile 1.359), its median lower still (45.5% of real points below it). Every map
     makes the 90th percentiles better by about as much (0.011 to 0.012, ± 0.003 to 0.004) and
     the 99th by 0.005 to 0.009, but all of them cost more around the median: holding a
     player's average on their projection, a longer top means a lower middle. Not all of a
     projection's miss is spread: on these projections the first running backs score 1.14
     points a game over theirs (15% of their real points land above their 90th percentile),
     while the quarterbacks, 0.28 over, miss at both ends (12% below their 10th percentile, 13%
     above their 90th; sd 0.931 of the real miss).

     | Team draws (sd) | Default | Hybrid | 0 (step 2) | 0.05 | 0.10 (step 3) | 0.15 | 0.20 |
     |-----------------|--------:|-------:|-----------:|-----:|--------------:|-----:|-----:|
     | Players: CRPS | 3.360 | 3.342 | 3.328 | 3.328 | 3.328 | 3.328 | 3.329 |
     | – quarterbacks' sd over the real miss | 1.006 | 1.017 | 0.931 | 0.939 | 0.961 | 0.997 | 1.046 |
     | Pairs: from real, on average | 0.036 | 0.081 | 0.028 | 0.026 | 0.022 | 0.023 | 0.032 |
     | – more than 2 se off | 4 | 12 | 5 | 4 | 3 | 3 | 6 |
     | Stacks (23,834 stack-games): CRPS | 10.228 | 10.211 | 10.207 | 10.206 | 10.206 | 10.212 | 10.237 |
     | – below the 10th percentile | 7.4% | 7.5% | 9.6% | 9.5% | 9.0% | 8.3% | 7.4% |
     | – above the 90th | 10.9% | 11.1% | 13.3% | 13.0% | 12.5% | 11.5% | 10.5% |
     | – above the 99th | 1.44% | 1.34% | 2.35% | 2.21% | 1.81% | 1.30% | 0.80% |
     | – with a bring-back: above the 90th | 9.8% | 10.4% | 12.1% | 11.9% | 11.6% | 11.0% | 10.3% |

     Players' CRPS doesn't move with the draw (step 3 against step 2: −0.0002 ± 0.0002), the
     quantile score of their 99th percentiles falls by 0.002 (± 0.001), and the stacks' CRPS is
     best at 0.05 to 0.10 (0.10 against none: −0.001 ± 0.003; 0.20: +0.030 ± 0.012). A draw of
     0.15 would put more of the stacks' top right (1.3% above the 99th percentile) at a slightly
     worse CRPS; the 0.10 kept is the one that brings the pairs nearest real:

     | Correlation of each pair's misses | Real (± 2 se) | Step 2 | Step 3 |
     |-----------------------------------|--------------:|-------:|-------:|
     | Quarterback with wide receiver 1 | +0.342 ± 0.040 | +0.341 | +0.358 |
     | – with wide receiver 2 | +0.327 ± 0.041 | +0.258\* | +0.273\* |
     | – with tight end 1 | +0.262 ± 0.043 | +0.239 | +0.255 |
     | – with running back 1 | +0.112 ± 0.045 | +0.087 | +0.118 |
     | Wide receiver 1 with wide receiver 2 | +0.027 ± 0.046 | −0.028\* | −0.011 |
     | – with tight end 1 | +0.022 ± 0.046 | −0.027\* | −0.010 |
     | Running back 1 with wide receiver 1 | +0.013 ± 0.045 | −0.020 | +0.003 |
     | – with running back 2 | −0.055 ± 0.047 | −0.088 | −0.071 |
     | Quarterback with the defence | −0.100 ± 0.045 | −0.051\* | −0.048\* |
     | Wide receiver 1 with the other defence | −0.166 ± 0.044 | −0.116\* | −0.114\* |

     \* More than two standard errors from real. The other seven pairs, across the game, move
     by 0.01 at most (the two quarterbacks +0.148 to +0.138, real +0.168).
   - **ETR's 6 December slate.** Over the 232 players in both slates who played (ETR
     projecting them for more than 0): Scrimmage's saved points for the week, moved onto ETR's
     projection (a player's scaled, a defence's moved), then left as they are, mapped to ETR's
     floor and ceiling or scaled to their width; and ETR's three numbers as the default
     simulator draws them (a two-piece normal):

     | ETR's 6 December slate | CRPS | Over Scrimmage on ETR's (± se) | Below the 10th | Above the 90th |
     |------------------------|-----:|-------------------------------:|---------------:|---------------:|
     | Scrimmage on the walk-forward's projections | 3.307 | +0.116 ± 0.081 | 7.3% | 11.2% |
     | Scrimmage on ETR's projections | 3.191 | | 6.5% | 12.5% |
     | – mapped to ETR's floor and ceiling | 3.191 | +0.000 ± 0.012 | 8.2% | 11.6% |
     | – mapped halfway | 3.187 | −0.004 ± 0.006 | 8.6% | 11.2% |
     | – scaled to their width | 3.188 | −0.003 ± 0.009 | 7.3% | 12.1% |
     | ETR's two-piece normal | 3.184 | −0.007 ± 0.013 | 9.1% | 12.5% |

     ETR's floor-to-ceiling width over Scrimmage's 10th-to-90th, median by position: 0.97
     (quarterbacks), 0.97 (running backs), 1.00 (wide receivers), 1.01 (tight ends), 1.04
     (defences). With each player's projection taken out of both, the two widths still
     correlate 0.82 for running backs and 0.81 for wide receivers (0.42 tight ends, 0.38
     quarterbacks), and neither predicted the size of a player's miss that week (correlations
     −0.27 to +0.16). ETR's ranges hold about what Scrimmage's already do; one week can't say
     more.
   - **Speed and tests.**
     - The draw takes well under a second a week; a week of Scrimmage still takes about 4
       minutes at 3,000 simulations, as in step 2.
     - `tests/test_slates.py`: each team's quarterback, backs, receivers and tight ends share
       one draw of the size asked, each keeping their average; a defence has none, and another
       team's draw is its own. The full suite passes (224 tests).
   - **What's left.**
     - Whether ETR's floors and ceilings should move Scrimmage's ranges, and how big each
       team's draw should be, are step 4's, on ETR's weeks as they are played: the draw's size
       was set on the walk-forward's projections, whose teams miss by more than their lines do
       (step 2), and ETR's sit near their lines.
     - The quarterback with his second wide receiver and with his own defence lasted this
       step, as did the first wide receiver with the other defence and the lopsided games
       (step 1): they go to the known gaps (5 and 6), with the quarterbacks' narrow ranges.
4. **Real slates.** Done. ETR's projections for five real weeks (weeks 10 to 14 of 2026, 15
   November to 13 December; the last version of each file) were played by Scrimmage and the
   other two simulators and scored against what happened. All 1,352 of ETR's quarterbacks,
   backs, receivers and tight ends over the five weeks are matched to their NFL IDs on the
   week's roster, each defence by its team, and each team's top-projected quarterback throws.
   Scrimmage now plays only the slate's games: a main slate leaves out the Thursday,
   Sunday-night and Monday games, which the walk-forward's whole-week slates had. On these weeks the three simulators
   score alike in the middle (CRPS 2.861 for Scrimmage, 2.864 for the default, 2.867 for the
   hybrid; within a standard error), but Scrimmage's top is the best by far. Real points land
   above its 99th percentile 2.0% of the time, against 4.9% (default) and 3.2% (hybrid), and
   its 99th percentiles score 0.239 against 0.314 and 0.279 (quantile score; differences 0.074
   ± 0.015 and 0.040 ± 0.011). Its pairs are nearest real (0.064 from real on average, against
   0.073 and 0.089), and its stacks' top is nearest (0.9% above their 99th percentile, against
   2.0% and 1.6%). The played weeks leave step 2's and step 3's sizes as they are:
   - each team is scaled all the way to its projections' total. Scrimmage's own totals miss
     real ones by as much as ETR's do, and five weeks can't tell any power in between from 1.
   - each team's draw stays at sd 0.10. Players' and stacks' CRPS can't tell 0.10 from 0 or
     0.15, and 0.10 to 0.15 puts the stacks' top nearest right.
   - each player keeps Scrimmage's own range. Moving it to ETR's floor and ceiling costs 0.006
     ± 0.003 in CRPS, and halfway 0.002 ± 0.002.
   - **The change.**
     - `ffsim walkforward --projections DIR` plays each week that has a projections file in
       DIR as its slate and skips the rest. The files are kept as `ffsim week` keeps them
       (DATE_vN.csv), and the last version of each date is taken for the regular-season week
       the nflverse schedule puts on it (`walkforward.projection_files`, `real_slate`).
       - Players are matched to their NFL IDs on the week's roster (`attach_ids` with the
         week), and a defence by its team (LAR as nflverse codes it, LA).
       - Quarterback links (`--qb-links`) come from starts before the week, and each player's
         real points from the week's stats (`History.points`).
     - In the scoring, only each team's top-projected quarterback is its "QB" (the others are
       QB2, QB3...), so a backup on the slate doesn't stand in for the starter in the pairs and
       stacks.
     - `Season.play` plays only the games with a slate team in them (`week_games(week, slate)`).
       - A week not yet played takes its games and lines from the schedule
         (`realdata.schedule_games`, with interim head coaches as `games_table` has them).
       - A week whose roster isn't out yet takes each team's latest (`realdata.latest_rosters`).
         nflverse's weekly rosters leave out a team on its bye, so the latest week alone
         left out the 2 to 6 teams coming off theirs.
       - On a real slate, which lists backups too, each team's starter is its top-projected
         quarterback.
     - `attach_ids` (the old engine's) takes each team's latest roster too, so a team coming
       off its bye is matched when a slate is run before the week's roster is out.
     - A player with no games behind them starts from their position's usual shares, as
       before. There were 17 such players on these slates, 4 of them projected over 3 points,
       among them two quarterbacks making their first start (Carson Beck and Kyle McCord), each
       throwing for his team.
   - **Matching.** All 1,352 were matched: 1,343 by name and team, and 9 by surname and team,
     each correct (three players ETR lists by a short first name: Drew Ogletree, Matt Hibner
     and Nick Singleton). Scrimmage gives 0.4 to 0.9% of the slate games' ball to players not
     on the slate; real players off ETR's lists got about 1 to 2% of it (weeks 12 and 13).
   - **The measure.** Each week was played at 3,000 simulations by each simulator as the
     walk-forward plays it. The default and hybrid had quarterback links from starts before
     the week and team spreads fitted on the seasons before 2026, and the hybrid had its
     profile fitted on 2017 to 2025. The draws were scored as the walk-forward scores an
     engine, with step 3's quantile scores, over the 1,272 slate players who played (52 games,
     1,274 stack-games). A standard error is that of a difference from Scrimmage's, from how
     it varies across the games. For the sizes, Scrimmage's points before step 2's centring
     were saved and centred again with each option:
     - each team's offence centred on its projections times its gap (their total over
       Scrimmage's own) to a power below 1, where 0 keeps Scrimmage's team total and shares it
       as ETR does;
     - team draws of sd 0 to 0.20;
     - step 3's maps to ETR's floor and ceiling.

     With power 1 and sd 0.10 this gives the engine's points to the last decimal.
     `ffsim walkforward --seasons 2026 --weeks 10 14 --engines default hybrid --projections
     data/raw/projections --qb-links --team-spread` scores the default and hybrid within
     0.005 of the rows below (CRPS 2.868 and 2.872). It scores 1,259 player-games, because the
     walk-forward counts a quarterback only in games he started.
   - **Results** (5 weeks, 1,272 player-games, 3,000 simulations a week):

     | Each player's real points | Default | Hybrid | Scrimmage | ETR's floor and ceiling |
     |---------------------------|--------:|-------:|----------:|-----------------------:|
     | CRPS, all | 2.864 | 2.867 | 2.861 | |
     | – over Scrimmage's (± se) | +0.003 ± 0.004 | +0.006 ± 0.005 | | |
     | – quarterbacks | 4.405 | 4.405 | 4.422 | |
     | – running backs | 2.546 | 2.550 | 2.538 | |
     | – wide receivers | 3.259 | 3.271 | 3.253 | |
     | – tight ends | 1.997 | 1.993 | 1.996 | |
     | – defences | 2.706 | 2.695 | 2.709 | |
     | Below the 10th percentile (ideally 10%) | 9.8% | 8.7% | 6.1% | 7.5% (the floor) |
     | Below the median (50%) | 47.8% | 51.0% | 50.4% | |
     | Above the 90th percentile (10%) | 12.4% | 13.1% | 12.0% | 11.9% (the ceiling) |
     | Above the 99th percentile (1%) | 4.87% | 3.22% | 2.04% | |
     | – quarterbacks | 3.6% | 2.7% | 1.8% | |
     | – running backs | 3.8% | 1.9% | 1.3% | |
     | – wide receivers | 7.5% | 5.1% | 3.8% | |
     | – tight ends | 4.0% | 2.9% | 0.7% | |
     | Quantile score, 10th percentile | 0.654 | 0.660 | 0.653 | 0.656 |
     | – 90th | 1.200 | 1.196 | 1.204 | 1.193 |
     | – 99th | 0.314 | 0.279 | 0.239 | |
     | – 99th, over Scrimmage's (± se) | +0.074 ± 0.015 | +0.040 ± 0.011 | | |

     Real points beat ETR's projections by 0.38 a player on average. Wide receivers beat them
     by 1.0 and quarterbacks by 1.2, while defences fell 0.9 short. ETR's floor and ceiling
     make about as good a 10th and 90th percentile as the simulators' do. Defences have the
     floor too high (12.5% of real scores below it) and the ceiling too high (5.8% above it).
     Quarterbacks and wide receivers have it too low (16.4% and 14.5% above the ceiling).

     Before any real score, on the same slates (the 1,456 players ETR projects over 0), all
     three sit on ETR's projections and as wide as ETR's ranges. The default simulator's 10th
     and 90th percentiles are fitted to them. Scrimmage's top is the longest:

     | Same slates, medians | Default | Hybrid | Scrimmage |
     |----------------------|--------:|-------:|----------:|
     | Average off the projection (mean, absolute) | 0.063 | 0.065 | 0.000 |
     | 10th-to-90th width over ETR's floor-to-ceiling | 0.98 | 0.94 | 1.00 |
     | 10th percentile minus the floor | 0.00 | 0.00 | 0.00 |
     | 90th percentile minus the ceiling | −0.13 | −0.28 | −0.16 |
     | 99th percentile over the projection | 3.69 | 4.18 | 4.37 |
     | – quarterbacks | 2.07 | 2.11 | 2.28 |
     | – running backs | 3.68 | 4.51 | 4.61 |
     | – wide receivers | 3.80 | 4.25 | 4.51 |
     | – tight ends | 4.94 | 5.40 | 6.10 |

     | Stacks and pairs | Default | Hybrid | Scrimmage |
     |------------------|--------:|-------:|----------:|
     | Stacks (1,274 stack-games): CRPS | 9.470 | 9.491 | 9.507 |
     | – over Scrimmage's (± se) | −0.038 ± 0.035 | −0.016 ± 0.034 | |
     | – below the 10th percentile | 7.2% | 8.2% | 6.9% |
     | – above the 90th | 12.2% | 11.9% | 11.2% |
     | – above the 99th | 1.96% | 1.65% | 0.86% |
     | Pairs: from real, on average | 0.073 | 0.089 | 0.064 |
     | – more than 2 se off (of 17) | 2 | 2 | 1 |

     With 52 games two standard errors are about 0.20 in a correlation, so five weeks say
     little about the pairs. The pairs off are:
     - the default's quarterback with the other defence (−0.29; real −0.55) and first backs
       across the game (−0.10; real +0.12);
     - the hybrid's quarterback with the other defence (−0.32) and the two quarterbacks (+0.31;
       real +0.09);
     - Scrimmage's first backs across the game (−0.08).

   - **Sizes.** Over the 104 team-games, each team's slate offence scored 87.1 real points on
     average. ETR's projections for it total 84.0, and Scrimmage's own average before centring
     83.5.
     - ETR's and Scrimmage's totals differ by 0.4% on average (sd 4.6%, log), and they miss real
       totals by as much: rms 22.84 and 22.79 points, correlation 0.464 and 0.473.
     - Scaling each team only part of the way to ETR's total does best at a power of 0.25 to
       0.5 on its gap, but by a hair (rms 22.75 against 22.84). The regression's power is 0.16
       ± 0.60, and a bootstrap's 80% interval is −0.40 to 1.20.
     - On Scrimmage's draws:

     | Scrimmage, options | Players: CRPS | Over now (± se) | 99th: quantile score | Stacks: CRPS | Over now (± se) | Above 90th | Above 99th | Pairs from real (off) |
     |---|---:|---:|---:|---:|---:|---:|---:|---:|
     | Now: power 1, draw 0.10 | 2.861 | | 0.239 | 9.507 | | 11.2% | 0.86% | 0.064 (1) |
     | Power 0.75 | 2.860 | −0.001 ± 0.002 | 0.238 | 9.486 | −0.021 ± 0.025 | 11.1% | 0.86% | 0.063 (1) |
     | Power 0.5 | 2.860 | −0.001 ± 0.004 | 0.237 | 9.473 | −0.034 ± 0.049 | 11.2% | 0.71% | 0.062 (1) |
     | Power 0.25 | 2.861 | −0.001 ± 0.005 | 0.236 | 9.469 | −0.039 ± 0.073 | 11.3% | 0.63% | 0.062 (1) |
     | Power 0 | 2.862 | +0.001 ± 0.007 | 0.235 | 9.472 | −0.035 ± 0.097 | 11.7% | 0.47% | 0.061 (0) |
     | Draw 0 | 2.860 | −0.001 ± 0.001 | 0.241 | 9.491 | −0.017 ± 0.017 | 12.1% | 1.41% | 0.071 (1) |
     | Draw 0.05 | 2.860 | −0.001 ± 0.001 | 0.239 | 9.494 | −0.013 ± 0.012 | 12.1% | 1.26% | 0.070 (1) |
     | Draw 0.15 | 2.863 | +0.002 ± 0.001 | 0.239 | 9.534 | +0.027 ± 0.019 | 10.6% | 0.47% | 0.062 (1) |
     | Draw 0.20 | 2.867 | +0.005 ± 0.003 | 0.245 | 9.584 | +0.077 ± 0.042 | 9.3% | 0.31% | 0.067 (0) |
     | Mapped to ETR's floor and ceiling | 2.868 | +0.006 ± 0.003 | 0.236 | 9.488 | −0.019 ± 0.016 | 12.0% | 1.02% | 0.069 (1) |
     | – halfway | 2.864 | +0.002 ± 0.002 | 0.237 | 9.496 | −0.011 ± 0.008 | 11.4% | 0.94% | 0.070 (1) |
     | Scaled to their width | 2.870 | +0.009 ± 0.002 | 0.229 | 9.490 | −0.018 ± 0.013 | 11.9% | 1.02% | 0.064 (1) |

     - No option moves players' CRPS by more than two standard errors but the draw of 0.20,
       the full map and the scaling to ETR's widths, and those cost.
     - The stacks' differences are within a standard error or two, and leaning a team toward
       Scrimmage's own total carries the widest errors (0.05 to 0.10).
     - The draw of 0.10 keeps the stacks' top near right (0.9% above their 99th percentile,
       11.2% above their 90th), where none leaves it short (1.4% and 12.1%), and its pairs are
       nearer real than with none (0.064 from real on average, against 0.071).
     - Scaling to ETR's widths makes the 99th percentiles a little better (0.229) but costs
       around the median (45.2% of real points below it), as on the walk-forward's floors and
       ceilings in step 3.
   - **Speed and tests.**
     - A week of Scrimmage on a real slate (9 to 12 games) takes 2.5 to 3.2 minutes at 3,000
       simulations, after about 2 minutes to ready the season. Week 15, not yet played, took
       its 16 games and lines from the schedule and played in 131 seconds at 40 simulations.
     - `tests/test_slates.py`:
       - a week to come takes its games and lines, interim coaches included, from the
         schedule, the same as the play-by-play's once played;
       - with a slate, only its games are taken;
       - a week whose roster isn't out plays each team's latest, with two passers a game;
       - each team's latest roster is kept through its bye, and a player is kept only on his
         latest team;
       - a real slate's starter is its top-projected quarterback.
     - `tests/test_history.py`:
       - the projections files are taken by week, the last version of each;
       - a real slate is matched on its week's roster, a later signing only from his week on;
       - a defence keeps its points under nflverse's team code;
       - a team's other quarterbacks aren't its "QB".
     - The full suite passes (231 tests).
   - **What's left.**
     - Real scores beat ETR's projections by 0.38 a player on these weeks (wide receivers by
       1.0, quarterbacks by 1.2). That is ETR's bias, not the spread's, and centring keeps it.
       Five weeks can't say whether it lasts.
     - The default and hybrid simulators' tops are too short on ETR's projections: 4.9% and
       3.2% of real points above their 99th percentiles, where on the walk-forward's own
       projections they were 1.9% and 1.1% (step 3). Both draw their ranges from ETR's three
       numbers (the hybrid with a shape fitted on the walk-forward's); Scrimmage's come from its
       games.
     - Phase 7 wires Scrimmage into `ffsim simulate`. Until then `ffsim walkforward
       --projections data/raw/projections` scores each week once it is played.
5. **Player props.** A prop's line and its over and under prices give a player's median and
   their chance of going over (passing, rushing and receiving yards; receptions; attempts;
   touchdowns). They become targets for the lines behind the player's points, as step 2's
   projection is for the points. Needs an odds feed with props: The Odds API's needs an API
   key, and nflverse has none. Without one this step waits: the phase closed without it on 17
   December 2026, and the step runs once a key is on hand.

### Phase 5: a play-by-play that reads like the real one (done)

Phases 1 to 4 made Scrimmage's games play like real ones; this phase makes them read like
them. The official play-by-play describes each play in a line of set phrases, for example
"(12:34) (Shotgun) 17-J.Allen pass short right to 0-K.Coleman to BUF 45 for 8 yards
(23-T.Smith)." Scrimmage's log holds what the engine plays: the clock, the down, the yards, how
the play ended and the offence's look. It doesn't hold who threw to whom, which way a run went,
who made the tackle or what a flag was for. This phase writes every simulated event in the
official style. It changes how games read, not how they play: the engine's draws stay as they
are, and each step's tests play games before and after it and get the same numbers. (Step 4
makes one exception, a fix the text found: kicks and turnovers that handed the engine the wrong
spot. Step 5 fixes two labels the reader had wrong for real games, flags before the snap and
the clock after a kneel that hands the ball over. The models fitted on them change a little,
and games play the same within noise.)

Measured with `python -m scrimmage describe` (step 1). It writes the descriptions of the
2025–26 regular-season games, each replayed twice with its line, each team's habits and the
players who played in it, as `players` does. Then a text classifier (logistic regression on the
words of each description and their pairs and triples, each game kept in one fold, as in
`check`) tries to tell real from simulated. There are three comparisons, each by event type
(passes, runs, sacks and scrambles, punts, kickoffs, kicks after a touchdown and field goals,
flags, timeouts):

- the real descriptions against the writer's own text of the same real plays, written from
  their log and the details their play-by-play holds: what the writer misses;
- the writer's text of the real plays against its text of the simulated ones, each written from
  what both hold (in step 1 their logs alone; from step 2 each with its real play's details):
  what the engine misses, as the text shows it (mostly the play classifier's gaps);
- the real descriptions against the writer's text of the simulated plays: both together.

Until step 3 players' names and jersey numbers are masked (each player reads "#P") and team
codes become the side's (OFF, DEF), so the classifier reads the phrasing, the numbers and
their order; the sentence says whose role each player has. From step 3 they are left in. The
AUC reads as in `check`: 0.5 means the classifier cannot tell.

The phase has five steps, fixed now. What the measure shows beyond them goes to the known gaps.

1. **Descriptions, and the measure.** Done. A writer (`scrimmage/describe.py`) reads the
   official text into its details and writes any event from its log and those details. Of
   2025's 45,074 regular-season events, 92% have every sentence read, and 99.96% of those come
   back word for word, names and team codes masked (2026: 35,170 events, 93% and 99.94%).
   `python -m scrimmage describe` writes every event of the 2025–26 regular-season games, real
   and replayed twice with their players, and has the text classifier tell them apart (two
   seeds):
   - the writer's text of real plays reads as the official text (AUC 0.50 to 0.57 by kind of
     event), told apart by the sentences it doesn't write yet: injuries, linemen reporting as
     eligible, the 10-second runoff (step 4);
   - written from their logs alone, simulated plays and kicks read as real ones (0.49 to 0.52),
     but flags don't (0.86: the log has no formation for a simulated flag) and timeouts only
     nearly (0.54 to 0.55: simulated ones come at 0:00 and 0:01 too often);
   - the official text against the simulated logs' text scores 1.00 for all but kicks and
     tries (0.63) and timeouts (0.55): what the log doesn't hold gives it away, the directions,
     tacklers, kick lengths and what each flag was for (steps 2 and 3).
   - **The change.**
     - `scrimmage/describe.py`:
       - `parse(desc, offence, defence)` reads a description sentence by sentence: the clock
         and the formation; the play (a catch, an incompletion, an interception, a run, a
         scramble, a sack, a kneel, a spike, a punt, a blocked punt, a kickoff, a field goal,
         an extra point, a two-point try or a timeout) with its players, length, direction,
         spot, yards, tacklers and the defenders who hit the quarterback or defended the pass;
         then what followed: fumbles and recoveries, muffs, laterals, touchbacks, returns, and
         each flag with its team, player, kind, yards, where it was enforced and whether it
         was declined or offset or undid the play. A reversed call starts the play again, and
         the sentences it doesn't read are kept.
       - `write(log, details, offence, defence)` writes each event: what the log holds (the
         clock, the spot, the yards, touchdowns and safeties, a field goal's distance, a
         timeout's number from the timeouts left) from the log, the rest from the details.
         Spots read as the official text has them (BUF 45, 50), yards as it words them (for
         no gain, for 1 yard, for -3 yards; a sack for 0 yards), and kickoffs, tries and
         timeouts have no clock. A play moved after it ended (by a fumble, a lateral, a muff
         or a flag enforced at a spot) takes its yards from the details.
       - `log_details(log)` gives an event without details what its log alone says: the
         formation from its shotgun and no-huddle columns; a pass's length from its air yards
         (deep beyond 15, as the official text has it); an interception caught at its air
         yards and a lost fumble recovered where the play ended, each returned to the next
         snap; punts and kickoffs returned to the next snap, without their length; a flag
         against the side its yards go against, one that moves nothing declined on a play and
         offset where it undid the play (as the official text has those, "Penalty"), and on a
         kick only "PENALTY." Every player is "#P".
       - `mask` takes names and team codes out for the measure.
     - Each simulated snap's log row keeps its own yards (`own_yards`): to where the play
       ended, as the official play-by-play counts them, where `yards` runs to the next snap
       and so takes in a flag after the play. Over 32 games every other column of the log is
       as it was.
     - `roles.replay_players(..., logs=[])` keeps each half's event log; logging changes no
       draw.
     - `python -m scrimmage describe` (`check.run_describe`) fits and replays as `players`
       does, for 2025–26, and writes the texts to `--out` (`out/describe`): `real.csv.gz` with
       each real event's official text and the writer's from its details and from its log
       alone, and `sim.csv.gz` with each simulated event's.
   - **The measure.** Each text is cut into its words, punctuation kept, and every run of one
     to three of them is weighted by how rare it is (tf-idf). A logistic regression tells the
     two sides apart, with five folds that keep each game whole and the same number of texts
     from each side (up to 20,000). In A, each real event's two texts are drawn together.
   - **Results** (two seeds; 80,243 real events, and 161,224 and 160,690 simulated). AUC by
     kind of event, seed 0 / seed 1; the sd over folds is 0.002 to 0.017:

     | Events | Real | Simulated | A: the writer | B: the engine | C: both |
     |--------|-----:|----------:|--------------:|--------------:|--------:|
     | Passes and spikes | 31,008 | 62,552 / 62,151 | 0.538 / 0.538 | 0.509 / 0.519 | 1.000 / 1.000 |
     | Runs and kneels | 24,018 | 49,307 / 49,361 | 0.570 / 0.574 | 0.512 / 0.513 | 1.000 / 1.000 |
     | Sacks and scrambles | 4,123 | 8,094 / 8,045 | 0.536 / 0.538 | 0.509 / 0.499 | 1.000 / 1.000 |
     | Punts | 3,493 | 7,354 / 7,385 | 0.512 / 0.513 | 0.514 / 0.495 | 1.000 / 1.000 |
     | Kickoffs | 4,966 | 9,866 / 9,742 | 0.516 / 0.516 | 0.503 / 0.493 | 1.000 / 1.000 |
     | Field goals and tries | 4,420 | 8,603 / 8,558 | 0.509 / 0.508 | 0.517 / 0.522 | 0.626 / 0.627 |
     | Flags | 4,418 | 8,308 / 8,411 | 0.542 / 0.543 | 0.861 / 0.865 | 1.000 / 1.000 |
     | Timeouts | 3,570 | 7,140 / 7,037 | 0.502 / 0.502 | 0.544 / 0.553 | 0.545 / 0.555 |

   - **What gives each side away** (the runs of words that weigh most):
     - A: on the official side, the sentences the writer doesn't write: "was injured during
       the play", "reported in as eligible", "10-second runoff avoided", "** Injury Update".
       On the writer's side, words every text has ("#P pass", "yard field goal"), which weigh
       more in a text without those sentences. In 2025, 7% of passes have a sentence the
       writer doesn't read, 14% of runs and 8% of flags (step 4's rows: injuries, linemen
       reporting as eligible, reviews, direct and aborted snaps).
     - B, flags: the formation. Real flags are printed with "(Shotgun)" 68% of the time,
       simulated ones never: the engine logs no formation for a flag, only whether the offence
       hurried (9.1% and 9.0% of simulated flags, 9.5% of real ones). Without the formation B
       is 0.51 and 0.52. Who is flagged matches: the defence 37% and 38% of the time (real
       37%), the offence 60% and 59% (61%), offset 3.1% and 3.0% (2.5%).
     - B, timeouts: the time. Simulated timeouts come at 0:00 0.34% and 0.46% of the time (real
       never), at 0:01 2.35% and 2.44% (real 0.64%), and at 0:02 0.39% and 0.54% (real 1.26%).
       Without the times B is 0.52 in both seeds. Only real ones include a fourth timeout
       (0.4%; step 4).
     - B, field goals and tries: the clock in a half's last seconds. Simulated field goals
       come at (:00) or (:01) 3.7% and 4.6% of the time (real 1.2%), and at (:02) to (:04)
       3.5% and 3.1% (real 8.2%). Snaps of any kind come at (:00) 0.09% and 0.11% of the time
       (real 0.002%).
     - B, kickoffs: "Touchback. PENALTY." 3.2% and 3.5% of the time (real 0.26%): the engine
       counts a kickoff out of bounds, which takes no time, as a touchback (until phase 9 step 4,
       which keeps the real kick's). Kickoffs are
       flagged as often (10.5% and 11.0%, real 10.9%).
     - B, the rest: single yard lines and clocks, near chance.
     - C: what the log doesn't hold: a pass's or run's direction, the tacklers, a kick's length
       ("punts 45 yards to"), a miss's side ("No Good, Wide Right"), and the player flagged
       and what for.
   - **Speed and tests.**
     - `describe` takes 3¾ minutes: the fit 45 seconds, the players' tables and replays 2¼
       minutes, writing 10 seconds and the classifier 40.
     - `tests/test_describe.py`: spots, yards and clocks; 22 real descriptions of every kind
       (a pick returned, a run pushed out of bounds, a split sack, a safety, a punt downed, a
       field goal wide right, a failed two-point try, a flag that undid a catch, a fumble, a
       lateral...) read and written back word for word; what the log holds is taken from the
       log; events written from the log alone; masking; the classifier near 0.5 on texts
       drawn alike and near 1 when every text on one side names a direction; and 2025's real
       events: nine in ten read whole, 99.8% of those written back word for word, and of
       every kind of event 99%. `tests/test_scrimmage.py`: logging changes no draw, and
       `own_yards` is set on every snap and only there, is a touchdown's yard line, and
       differs from `yards` on most plays with a flag after them. The full suite passes (239
       tests).
   - **What's left.**
     - Step 2 brings each simulated event its real play's details. A simulated flag also takes
       its real one's formation, and a kickoff out of bounds its own wording.
     - Simulated field goals, timeouts and snaps in a half's last seconds come later than
       real ones: gap 2.
     - Step 4 writes the sentences the writer doesn't yet (injuries, linemen reporting as
       eligible, reviews, the 10-second runoff, a fourth timeout).
2. **The real play behind each simulated one.** Done. The engine draws each snap, punt,
   kickoff and flag from real ones of its situation. Each simulated event now records the real
   one it drew, and the writer tells it with that play's details, moved to where the simulated
   game had it: a pass's length and direction, a run's or a scramble's direction and gap, how
   the ball carrier went down (tackled, by one defender or two, or pushed or run out of
   bounds), a flag's kind, the side that committed it, whether it was declined or offset and
   the formation it came in, a kick's length, where it landed and the return, and fair
   catches, touchbacks, downed, out-of-bounds and blocked kicks, muffs and laterals. What the
   simulated game changed (the yards, spots, clock, score and timeouts) stays its own. Field
   goals, extra points, two-point tries, kneels and spikes, which the engine plays from
   models, take a real one's details of the same kind and result (a miss wide right, a
   two-point pass broken up). Timeouts hold nothing beyond their log. Two seeds:
   - the official text against the writer's text of simulated events (C) falls from 1.00 to
     0.51 to 0.59 by kind of event (field goals and tries from 0.63 to 0.54 and 0.55), near
     what the writer misses on real ones (A, 0.50 to 0.57);
   - the writer's text of real events against simulated ones (B) is 0.50 to 0.55 for every
     kind of event. Flags fall from 0.86 to 0.54 and 0.55 with their formation, and a kickoff
     out of bounds reads as one: "Touchback. PENALTY." on 0.02% and 0.03% of simulated
     kickoffs (step 1 3.2% and 3.5%, real none);
   - drawn at its real play's own yard line and from the same season, a simulated play reads
     word for word as the writer's text of the real one, the clock and the offence's hurry
     aside (156 of 156 in 32 simulated 2025 games).
   - **The change.**
     - The engine (`models.py`, `engine.py`). Each pool of real events (plays, last-second
       throws, flags, punts, kickoffs) keeps each one's row in the log it was fitted on, and
       the model keeps those events' game and play id (`GameModel.sources`). Each simulated
       snap, flag, punt and kickoff logs the real event it drew (`source`). Field goals,
       tries, kneels, spikes and timeouts, which come from models, log none. Over 60 games
       each names a real event of its own kind that ended as it did (a catch, an
       incompletion, an interception, a lost fumble), and with the pools' sources taken out
       every number of the games and every other column of the log are as they were.
     - `describe.sim_details(log, sources)` takes each simulated event's details from its
       real play:
       - A snap keeps every detail, its spots moved by the difference between the simulated
         and real yard lines. The engine draws snaps by situation: the median one is drawn at
         its real play's own yard line, 80% within 4 yards of it. One that ended as its real
         play did (the same yards, touchdown and safety) is that play, moved: 99% of them.
       - A snap that didn't (a real touchdown run from farther out, stopped short; a catch
         drawn near the goal line that now scores) keeps the play's look (its length,
         direction, gap and how the carrier went down) and takes the rest from the log:
         0.4% of runs and sacks, 0.7% of passes and scrambles.
       - After an interception or a lost fumble the engine snaps where the real play's next
         snap was, so the return stays where it was and only the play's first part moves.
       - A flag keeps its kind, the side that committed it, whether it was declined or
         offset, and its formation, with the simulated offence's hurry. The play it wiped out
         moves to the simulated spot: one that now reaches the goal line is a touchdown
         nullified by the penalty, and a touchdown from closer in is stopped short. Its yards
         and where it was enforced are the simulated game's.
       - A punt lands where its real one did (the engine snaps next where that one's next
         snap was), its length counted from the simulated line; one that would fly under 10
         yards is written from the log. A kickoff is its real one: the engine snaps where
         that one's next snap was. A free kick after a safety is a real returned free kick
         from the 20, moved to end where the simulated game snaps next.
       - Field goals, extra points, two-point tries, kneels and spikes take a real one's
         details of the same kind and result, a field goal's of about the same length, from
         the simulated game's season: two-point tries read "(Pass formation)" or "(Run
         formation)" 18% to 22% of the time in 2021–22 and at most 1.1% since 2024. Only real
         ones read whole, with nothing after them that moved the ball, are drawn.
       - Two tacklers: since 2025 the official text writes them "(A, B)" after a loss (99%
         and 98% of the time) and "(A; B)" otherwise (97% and 99%); before 2025 either way,
         with a comma 80% to 97% of the time after a loss and 27% to 42% otherwise. A drawn
         play's are written as the simulated game's season writes them.
       - A play the reader can't read is written from its log alone: 0.2% of passes and 0.6%
         of runs, mostly aborted snaps and a note of who is at quarterback (step 4's rows). A
         real one is too, now (`_read`; in step 1 it was written from what little was read),
         so that what the reader misses reads alike on both sides.
       - Each event's details name the real event they come from.
     - `describe` joins each pool's real events to their play-by-play and prints how the
       simulated events were written.
     - The measure's folds keep each real game whole on both sides: a simulated event goes
       with the real game its details come from. Otherwise a real kickoff learned on one side
       was met again on the other, as a simulated one's details, and kickoffs' B fell below
       chance (0.43).
   - **Results** (two seeds; 80,243 real events, and 161,224 and 160,690 simulated). AUC by
     kind of event, seed 0 / seed 1; the sd over folds is 0.001 to 0.020:

     | Events | Real | Simulated | A: the writer | B: the engine | C: both |
     |--------|-----:|----------:|--------------:|--------------:|--------:|
     | Passes and spikes | 31,008 | 62,552 / 62,151 | 0.539 / 0.538 | 0.511 / 0.517 | 0.542 / 0.552 |
     | Runs and kneels | 24,018 | 49,307 / 49,361 | 0.571 / 0.574 | 0.512 / 0.523 | 0.578 / 0.585 |
     | Sacks and scrambles | 4,123 | 8,094 / 8,045 | 0.537 / 0.538 | 0.511 / 0.513 | 0.546 / 0.550 |
     | Punts | 3,493 | 7,354 / 7,385 | 0.513 / 0.513 | 0.525 / 0.520 | 0.535 / 0.528 |
     | Kickoffs | 4,966 | 9,866 / 9,742 | 0.516 / 0.517 | 0.501 / 0.496 | 0.516 / 0.513 |
     | Field goals and tries | 4,420 | 8,603 / 8,558 | 0.510 / 0.508 | 0.526 / 0.537 | 0.536 / 0.549 |
     | Flags | 4,418 | 8,308 / 8,411 | 0.542 / 0.543 | 0.539 / 0.552 | 0.569 / 0.577 |
     | Timeouts | 3,570 | 7,140 / 7,037 | 0.502 / 0.502 | 0.544 / 0.553 | 0.545 / 0.555 |

     Seed 0's simulated events, by how they were written: 99.1% of passes as drawn (0.7% told
     from the log, 0.2% unread), 99.0% of runs (0.4%, 0.6%), 99.2% of sacks and 99.3% of
     scrambles; 99.9% of flags (6 unread), 99.6% of punts (25 unread, 5 that would have flown
     under 10 yards) and 99.5% of kickoffs (of the 48 free kicks after a safety, 46 a real one
     moved; 4 unread). All 10,504 field goals, tries, kneels and spikes took a real one's
     details.
   - **What gives each side away** (the runs of words that weigh most):
     - B, punts: "RECOVERED by OFF-#P". 0.77% of real punts are muffed and recovered by the
       kicking side, which the engine doesn't play (gap 7).
     - B, flags: "(Kick formation)", 0.41% of real flags, which come on tries and field goals
       where the engine draws none; and "(Shotgun)", 71.0% and 70.8% of simulated flags
       against 67.8% of real ones, as the pool's 2021–26 flags have it (gap 4).
     - B, field goals and tries, and timeouts: the clock in a half's last seconds, as in step
       1 (gap 2). And a blocked field goal is drawn only where nothing followed it: 1.0% and
       1.2% of simulated field goals read "BLOCKED", 1.8% of real ones (gap 7).
     - B, the rest: single yard lines, yards and clocks, near chance; snaps at (:00) (gap 2).
       What the real plays bring comes about as often as in real games: two tacklers on 40.9%
       and 40.8% of simulated runs (real 41.2%) and 10.9% of passes (11.5%), passes pushed
       out of bounds 10.0% of the time (9.8%), punts fair caught 27.5% and 28.4% (27.8%),
       kickoffs for a touchback 18.4% and 18.3% (18.7%).
     - C: A's tells and B's together. The sentences the writer doesn't write yet ("was
       injured during the play", "reported in as eligible"; step 4), and the texts written
       from the log alone, which official ones never read like: "#P punts, Center-#P." with
       no length (0.4% and 0.3% of simulated punts), "pass short to" (0.06% and 0.08% of
       passes).
   - **Speed and tests.**
     - `describe` takes 4¼ minutes: the fit 45 seconds, the players' tables and replays 2¼
       minutes, writing 27 seconds (step 1: 10; simulated events are now written from their
       real plays) and the classifier 45.
     - `tests/test_describe.py`: 16 simulated events written from the real plays behind them
       (a catch drawn ten yards farther out, a touchdown run stopped short, a catch that now
       scores, an interception whose return stays where it was, a punt from farther back, a
       kickoff, a flag that wiped out a catch, one near a goal line, a play wiped out at the
       1 that would have scored, a play the reader can't read, two tacklers as 2021 wrote
       them, a field goal wide right, an extra point, a failed two-point try, a spike, and a
       run the log alone writes); the same seed, the same text; the real game behind each;
       and a real play the reader can't read written from its log alone too.
       `tests/test_scrimmage.py`: each simulated snap, flag, punt and kickoff names a real
       event of its kind that ended as it did, the rest none, and taking the sources out of
       the pools changes no draw. The full suite passes (241 tests).
   - **What's left.**
     - Punts the kicking side recovers and blocked field goals that are returned or
       recovered, which the engine doesn't play: gap 7. Flags on tries and kicks, which it
       doesn't draw, and flags' formation as 2021–26 had it: gap 4. Field goals, timeouts
       and snaps in a half's last seconds: gap 2.
     - The reader leaves 0.2% of real passes and 0.6% of runs unread, written from their
       logs alone on both sides: mostly aborted snaps and a note of who is at quarterback
       (step 4's rows), and some rarer kicks (a punt downed by a team with no player named,
       a blocked punt out of bounds, an onside kick nobody tried to return).
     - Step 3 names the players; step 4 writes the sentences the writer doesn't yet.

3. **Names.** Done. Every player in a simulated event's text is named as the official text
   names them: jersey number, initial and surname ("17-J.Allen").
   - The passer, the target and the ball carrier are the player layer's picks, which the engine
     now logs play by play.
   - Everyone else the real play names is the simulated side's player of the real one's role:
     tacklers, pass rushers, defenders of a pass, interceptors, fumble forcers and recoverers,
     kickers, punters, long snappers, holders, returners and players flagged. The role is the
     position group and the depth by snaps in earlier games; returners and kickoff kickers go
     by their order.

   Two seeds:
   - With names left in, B (the writer's text of real events against simulated ones) is 0.52
     to 0.57 by kind of event, against 0.50 to 0.55 with them taken out, as in step 2. The
     names that give the simulated side away carry players' own habits, which their role's
     average doesn't: a back's gaps, a kicker's lengths, a team's punts, the star pass rushers
     (gap 8).
   - The defenders' lines the texts credit match by role: 64.5 tackles a team-game real
     against 65.0 and 64.5 simulated, and each group's starters within 0.2 tackles (LB1 7.64
     against 7.63 and 7.56; S1 5.84 against 5.85 and 5.81; CB1 4.27 against 4.18 and 4.10).
   - **The change.**
     - `scrimmage/names.py` builds the table of each 2021–26 regular-season game's players:
       those who played in it (snap counts) and those its text names, 145,993 players' games.
       For each player it keeps:
       - the official name: the jersey and spelling the game's own text gives them. For one
         it doesn't name, the week's roster jersey and the spelling the text gives them
         elsewhere (that season with that team first), else players.csv's short name. 2021's
         text adds a suffix to two players ("30-M.Carter II"), kept as part of the name.
       - the position group (QB, RB, WR, TE, OL, DL, LB, CB, S, K, P, LS): from the week's
         depth chart, else the roster's or the snap counts' position.
       - the depth in the group: by snaps a game in the group's unit (offence, defence,
         kicking) in the team's earlier games that season. Those who played in the unit in
         this game come first; one without an earlier game goes by this game's snaps.
       - the order among the team's punt returners, kickoff returners and kickoff kickers: by
         returns (or kickoffs) a game in earlier games, those who did it in this game first.
         The first kickoff kicker is the punter in 353 of the 3,134 team-games (15-C.Waitman
         for SF and 39-T.Doman for BUF in 2026), and someone other than the kicker in 9 more.

       A name in a game's text is resolved to its player by the jersey and surname on either
       team's roster that week; then by the surname and initial that week; then that season.
       That resolves 111,876 of 111,886 names (12 of 697,743 occurrences are left). Where the
       play-by-play also gives the passer, receiver, punter, kicker or interceptor by ID, the
       two agree on all but 2 of 199,041 plays.
     - The engine logs who the player layer picked on each play:
       - `passer`: the quarterback in, on every snap;
       - `receiver`: the receiver of a thrown pass;
       - `carrier`: the ball carrier of a run, a scramble or a catch.

       On a successful two-point try it logs the passer and receiver, or the runner. The picks
       match the box score credit for credit, and logging them changes no draw.
     - `describe.sim_details(..., names=...)` writes each simulated event with names
       (`names.Names.cast`):
       - The play's passer, target and carrier are the logged picks. On a play without picks
         (a flag), the passer is the quarterback the offence has in.
       - Each other name is its real player's role in the real game, played by the simulated
         side's player of that role in the replayed game: the same depth, else the next deeper
         free player, else the nearest shallower one. Then the related groups: a cornerback's
         role falls to a safety.
       - Two names in one play are never one player.
       - A name the table doesn't hold takes the role its field gives: a tackler is a
         linebacker, a fair catch the first punt returner.
       - A tackler the log alone writes (after a play told from the log) gets a role drawn as
         real tacklers' roles are.
       - A successful two-point try is a real one of the kind the player layer played: a pass
         or a run.
     - `describe` replays each game with its real starting quarterback as the passer: the one
       who threw, was sacked or scrambled on the team's first dropback (`roles.real_starters`).
       `players` instead takes the quarterback with the most dropbacks a game in the team's
       other games. The two differ in 74 of the 3,134 team-games of 2021–26: Murray rather
       than Brissett for ARI in week 2 of 2025, Wilson rather than Dart for NYG. The simulated
       game's main passer now differs from the real game's in 2.7% of the 1,920 replayed
       team-games (3.9% with `players`' choice); these are mostly games whose real starter
       left early.
     - The measure leaves names and team codes in (`masked=True` takes them out, as before).
       - Each real game's texts are kept in one fold with its replays' texts, which name the
         same players.
       - A fold's texts are left out of the other folds' training where they tell the same
         real play. A real play is never learned on one side and met again, copied, on the
         other. (Step 2 instead kept a simulated event with the real game its details came
         from.)
     - `describe.defender_lines` credits each defender with what the texts read:
       - a tackle for each tackler named after a run, a catch, a scramble or a return;
       - a sack, shared out among those named;
       - a pass defended, and an interception.

       Each defender's role is from the game the text belongs to (a replay's, from the real
       game it replays), counted by team-game.
   - **Results** (two seeds; 80,243 real events, and 160,679 and 160,939 simulated). AUC by
     kind of event, seed 0 / seed 1, names left in, and B and C with names taken out; the sd
     over folds is 0.001 to 0.017:

     | Events | A: the writer | B: the engine | C: both | B, masked | C, masked |
     |--------|--------------:|--------------:|--------:|----------:|----------:|
     | Passes and spikes | 0.539 / 0.539 | 0.533 / 0.522 | 0.564 / 0.555 | 0.508 / 0.509 | 0.541 / 0.543 |
     | Runs and kneels | 0.577 / 0.579 | 0.551 / 0.553 | 0.613 / 0.612 | 0.508 / 0.510 | 0.573 / 0.574 |
     | Sacks and scrambles | 0.540 / 0.537 | 0.549 / 0.552 | 0.580 / 0.582 | 0.522 / 0.513 | 0.555 / 0.544 |
     | Punts | 0.515 / 0.515 | 0.537 / 0.545 | 0.547 / 0.555 | 0.506 / 0.521 | 0.515 / 0.532 |
     | Kickoffs | 0.518 / 0.517 | 0.548 / 0.546 | 0.562 / 0.561 | 0.501 / 0.507 | 0.515 / 0.526 |
     | Field goals and tries | 0.509 / 0.509 | 0.533 / 0.529 | 0.541 / 0.537 | 0.539 / 0.540 | 0.546 / 0.547 |
     | Flags | 0.543 / 0.543 | 0.552 / 0.565 | 0.582 / 0.590 | 0.547 / 0.542 | 0.575 / 0.569 |
     | Timeouts | 0.502 / 0.501 | 0.539 / 0.535 | 0.541 / 0.537 | 0.553 / 0.541 | 0.554 / 0.541 |

     With names taken out, every comparison is within noise of step 2's. Before kickoff
     kickers had their own order, they were named by position, so a team that kicks off with
     its punter read wrong, and kickoffs' B was 0.577.

     Defenders' lines, a team-game, real against simulated (seed 0 / seed 1):

     | Role | Tackles | Sacks | Passes defended | Interceptions |
     |------|--------:|------:|----------------:|--------------:|
     | LB1 | 7.64: 7.63 / 7.56 | 0.15: 0.17 / 0.18 | 0.27: 0.23 / 0.23 | 0.072: 0.060 / 0.063 |
     | LB2 | 5.68: 5.72 / 5.65 | 0.23: 0.23 / 0.23 | 0.23: 0.21 / 0.18 | 0.036: 0.035 / 0.042 |
     | LB3 | 2.91: 3.21 / 3.29 | 0.30: 0.25 / 0.24 | 0.12: 0.11 / 0.10 | 0.017: 0.015 / 0.023 |
     | LB5 and deeper | 4.98: 4.30 / 4.26 | 0.22: 0.17 / 0.16 | 0.12: 0.09 / 0.08 | 0.024: 0.014 / 0.016 |
     | S1 | 5.84: 5.85 / 5.81 | 0.06: 0.05 / 0.04 | 0.30: 0.30 / 0.32 | 0.119: 0.143 / 0.142 |
     | S2 | 5.29: 5.21 / 5.18 | 0.04: 0.04 / 0.04 | 0.30: 0.30 / 0.28 | 0.106: 0.108 / 0.111 |
     | CB1 | 4.27: 4.18 / 4.10 | 0.02: 0.02 / 0.02 | 0.66: 0.60 / 0.63 | 0.109: 0.133 / 0.135 |
     | CB2 | 3.80: 3.97 / 3.96 | 0.02: 0.02 / 0.02 | 0.61: 0.55 / 0.60 | 0.091: 0.108 / 0.098 |
     | CB3 | 2.96: 3.18 / 3.19 | 0.04: 0.03 / 0.03 | 0.42: 0.40 / 0.40 | 0.075: 0.066 / 0.064 |
     | DL1 | 2.58: 2.79 / 2.78 | 0.39: 0.41 / 0.44 | 0.17: 0.17 / 0.17 | 0.009: 0.010 / 0.010 |
     | DL2 | 2.36: 2.53 / 2.41 | 0.25: 0.26 / 0.27 | 0.12: 0.10 / 0.11 | 0.005: 0.005 / 0.002 |
     | All | 64.45: 64.97 / 64.53 | 2.51: 2.41 / 2.46 | 4.02: 3.71 / 3.77 | 0.770: 0.818 / 0.814 |

     - Passes defended: 3.71 and 3.77 a team-game against 4.02. The official text names a
       defender on more incompletions each season (28.6% in 2021, 30.7% in 2023, 32.1% in
       2025, 33.3% in 2026), and the drawn plays come from all of 2021–26.
     - Interceptions: 0.82 and 0.81 against 0.77, the engine's own rate (0.76 against 0.72 in
       the box scores at the top).
     - A role deeper than the replayed side has players for goes to the deepest it has.
       LB5 and deeper make 4.30 and 4.26 tackles against 4.98, mostly fewer on runs (1.60
       against 2.04), and LB3 make 3.21 and 3.29 against 2.91.
   - **What gives each side away** (the runs of words that weigh most; B, names left in):
     - Runs (0.55, against 0.51 masked): a back's own gaps and directions. "24-B.Corum up the
       middle", "17-J.Allen left guard" and "33-J.Williams left tackle" point to real runs;
       "4-J.Cook right end" and "38-R.Stevenson right end" to simulated ones. A drawn run
       keeps its real carrier's direction and gives it to the simulated carrier.
     - Passes, sacks and scrambles: defenders above or below their role's average.
       "(1-M.Parsons)", "(95-M.Garrett)" and "(41-P.Wilson)" point to real plays, and so does
       "(12-T.Hunter)": JAX's two-way player is listed a receiver, so he never defends in the
       simulated games. "(22-J.Smith)", "(8-Ja.Horn)" and "(2-H.Landry)" point to simulated
       ones. Receivers' own routes also show: "left to 7-B.Thomas" is real.
     - Kickoffs: kickers' own lengths. "42-E.Evans kicks 65" and "2-E.McPherson kicks 60"
       are real; "34-D.Zvada kicks 65" and "7-H.Butker kicks 65" are simulated.
     - Punts: a team's punts, read with its long snapper. "Center-48-M.Fraboni, out of
       bounds" is real; "Center-69-T.Ott, out of bounds" is simulated.
     - Flags: players flagged more than their role's average ("on TEN-55-J.Latham").
     - Field goals and tries, and timeouts: the clock in a half's last seconds, as before
       (gap 2).
     - C: A's tells and B's together, and "#P". Texts written from the log alone name nobody:
       0.33% of simulated texts and 0.20% of the writer's texts of real events.
   - **Speed and tests.**
     - `describe` takes 7 minutes (two seeds side by side): the fit 1 minute, the replays 2½,
       the names table 25 seconds, writing 35 seconds, and the classifier 2¼ minutes (names
       left in and taken out).
     - `tests/test_names.py`:
       - names resolved by jersey and surname, by surname and initial when the jersey
         changed or is missing, by the season's roster, and the other team's same jersey
         told apart;
       - depth by earlier games with this game's players first;
       - returners' and kickoff kickers' order;
       - official names (the game's own, the week's jersey with another game's spelling, the
         short name);
       - the role mapping: the picks, the next deeper player, the related groups, returners,
         kickoff kickers, a field goal's kicker, names no table holds, and unnamed tacklers.
     - `tests/test_describe.py`: a simulated game's events named with its players (a catch,
       an interception returned and tackled by the intended receiver, a kickoff by a punter,
       and a flag with no picks); no real player's name left; the same seed, the same text.
     - `tests/test_players.py`: the logged passer, receivers and carriers match the box score
       credit for credit, and logging changes no draw.
     - The full suite passes (246 tests).
   - **What's left.** Players' own habits in the drawn plays (gap 8). The rows besides plays
     (injuries, linemen reporting as eligible, quarter ends): step 4.
4. **The game's own rows.** Done. A game's text has rows besides its plays:
   - its start and end, and the end of each quarter;
   - timeouts, numbered as the officials number them;
   - injuries, where the player layer takes a player out (and the player absent after);
   - replay reviews and challenges, as often as real games have them;
   - linemen reporting as eligible, and aborted and direct snaps.

   Each play also starts where the last one ended. Measured on whole drives' text as well as
   single plays.

   The writer now reads and writes all of these, and every simulated game has them:
   - "GAME" before a game's first event, "END QUARTER n" after each quarter's last and "END
     GAME" after its last, in both sides' texts (the real event log leaves them out).
   - Timeouts numbered as the officials number them, a team's first to third of the half
     ("Timeout #2 by KC at 09:50."), counting one a lost challenge cost.
   - Replay reviews and challenges as the drawn play had them, with the ruling as first made
     where a review reversed it, kept only where the play went as drawn. A challenge is kept
     where the team could have made it: with a timeout left and, if it failed, one to spare
     for those the team calls later in the half. In the last two minutes of a half and in
     overtime the replay official reviews the call instead. A failed challenge costs a
     timeout ("(Timeout #1.)"), and the team's later timeouts in the half are numbered past
     it.
   - Injuries. A player the player layer takes out "was injured during the play" on their
     last play (the engine now logs who left after each play) and is out for good. A drawn
     play's injury falls on the simulated side's player of the injured one's role, who is out
     from the next event and comes back as real players do: 57% of 2025–26's injured players
     came back (the defence's 62%, the offence's 51%) after a median of 9 events, with "**
     Injury Update: KC-87-T.Kelce has returned to the game." at the end of the play they come
     back on. A player out plays no role in the drawn plays.
   - Linemen reporting as eligible, direct snaps and aborted snaps as the drawn play had
     them. A play huddled in the real game that the simulated offence hurried keeps its
     report as often as real hurried plays have one: 0.12 times as often under center
     (2021–26: 0.66% of hurried snaps against 5.51% of huddled ones) and 0.29 times in the
     shotgun (0.17% against 0.59%).
   - Measurements as the drawn play had them. A real player's return and a runoff are left
     out: the simulated game has its own.
   - Notes go where the official text puts them: an injury after the play's own parts and
     before its flags and the replay's notes, a return after the injuries.

   Read back, 99.87% of 2025's 44,953 events are read through, and 99.98% of those come back
   word for word (names and team codes masked, as in step 1; timeouts 99.6%). 2026's 35,063
   events: 99.88% and 99.96% (timeouts 99.0%). Step 1 read 92% through.

   Each play starts where the texts before it in its game left the ball
   (`describe.ball_path`, `continuity`), as often as in real games:

   | Text | Plays whose start and the ball before it the text tells | Start where the ball was |
   |------|--------------------------------------------------------:|-------------------------:|
   | Real, official | 54,031 | 99.74% |
   | Real, the writer's | 54,098 | 99.72% |
   | Simulated (seed 0 / seed 1) | 108,524 / 108,792 | 99.80% / 99.78% |

   Getting there took:
   - Offsetting flags leave the ball where they were enforced (where the play started if it
     was no play). A text not read through leaves the ball unknown.
   - After a turnover the engine snaps where the real play's next snap was. A drawn
     turnover whose real text ends elsewhere (a flag after it), or whose next snap the
     engine didn't know, is told from the log: a pass picked off where the other side snaps
     next and downed there, a fumble recovered where the play ended and run back to there.
     A fumble recovered where the next snap is has no return sentence, and a pick has "for
     no gain": of 2024–26's lost fumbles not run back, 501 read with no return and 46 "for
     no gain"; of its picks, 15 and 330.
   - A snap aborted and lost is drawn as the real one: the fumble moves with the line, the
     recovery and the return stay where they were. These were written from the log alone,
     so "FUMBLES, RECOVERED by" with no one forcing it read 0.15 times a game, against 0.03
     real; now 0.055. The rest are mostly real laterals at the end of a half, told from the
     log.
   - Kicks and turnovers that handed the engine the wrong spot: the one change to how games
     play (below).

   - **Results** (two seeds; 82,673 real events and game rows, and 165,892 and 166,348
     simulated; 10,347 real drives, 21,199 and 21,347 simulated). AUC by kind of event, seed
     0 / seed 1, names left in, and B and C with names taken out; the sd over folds is 0.002
     to 0.021:

     | Events | A: the writer | B: the engine | C: both | B, masked | C, masked |
     |--------|--------------:|--------------:|--------:|----------:|----------:|
     | Passes and spikes | 0.500 / 0.500 | 0.537 / 0.537 | 0.539 / 0.538 | 0.514 / 0.515 | 0.515 / 0.517 |
     | Runs and kneels | 0.500 / 0.500 | 0.577 / 0.579 | 0.578 / 0.580 | 0.516 / 0.528 | 0.516 / 0.529 |
     | Sacks and scrambles | 0.500 / 0.500 | 0.555 / 0.552 | 0.556 / 0.552 | 0.530 / 0.530 | 0.530 / 0.530 |
     | Punts | 0.500 / 0.500 | 0.558 / 0.554 | 0.558 / 0.554 | 0.531 / 0.520 | 0.532 / 0.521 |
     | Kickoffs | 0.500 / 0.500 | 0.547 / 0.535 | 0.548 / 0.536 | 0.508 / 0.502 | 0.509 / 0.502 |
     | Field goals and tries | 0.500 / 0.500 | 0.523 / 0.527 | 0.524 / 0.527 | 0.529 / 0.536 | 0.528 / 0.536 |
     | Flags | 0.500 / 0.500 | 0.548 / 0.552 | 0.548 / 0.552 | 0.533 / 0.537 | 0.533 / 0.538 |
     | Timeouts | 0.500 / 0.500 | 0.536 / 0.543 | 0.536 / 0.544 | 0.540 / 0.541 | 0.540 / 0.542 |
     | Whole drives | 0.506 / 0.506 | 0.571 / 0.575 | 0.573 / 0.578 | 0.559 / 0.561 | 0.560 / 0.562 |

     - A is 0.500 for every kind of event: the writer now misses nothing the classifier
       finds (step 3: 0.501 to 0.579). So C comes down to B (step 3's C: 0.537 to 0.613).
       On whole drives A is 0.506: texts written from the log alone.
     - B is within noise of step 3's, except runs (0.551 and 0.553 then) and punts (0.537
       and 0.545). Runs carry linemen reporting as eligible, a team's habit (gap 8): with
       the reports taken out of both sides' texts, runs' B drops 0.016 (seed 0). Punts' tells
       are gap 7's: the kicking side recovering a muff ("RECOVERED by").
     - Whole drives, B: "57-B.Fisher reported in" and "(Punt formation) PENALTY" point to
       real drives; "(:00)", "(:01)" (gap 2) and backs' own gaps ("middle to CHI", "guard
       to DET", gap 8) to simulated ones.

     The game's own rows and notes, a game (real against seed 0 / seed 1):

     | Row | Real | Simulated |
     |-----|-----:|----------:|
     | Quarter ends | 3.06 | 3.05 / 3.07 |
     | Timeouts | 7.44 | 7.40 / 7.45 |
     | Timeout #3 | 1.57 | 1.50 / 1.50 |
     | Timeout #4 | 0.03 | 0 / 0 |
     | Timeouts a lost challenge cost | 0.27 | 0.17 / 0.16 |
     | Injuries | 3.23 | 3.18 / 3.07 |
     | Returns to the game | 2.36 | 1.80 / 1.78 |
     | Replay reviews | 0.69 | 0.51 / 0.48 |
     | Challenges | 0.57 | 0.39 / 0.37 |
     | Rulings reversed | 0.83 | 0.55 / 0.53 |
     | Linemen reporting as eligible | 5.00 | 3.37 / 3.49 |
     | Direct snaps | 0.59 | 0.47 / 0.41 |
     | Aborted snaps | 0.32 | 0.37 / 0.40 |
     | Measurements | 0.08 | 0.02 / 0.02 |
     | Runoffs | 0.08 | 0 / 0 |

     Injured players come back 57% and 58% of the time (real 57%), after a median of 8
     events (real 9), and are named while out 0.1% and 0.2% of the time (real 0.4%).
     Reviews, challenges, a fourth timeout, runoffs and returns with no injury before them
     are what the engine doesn't play (gap 9). Eligible reports, direct snaps and
     measurements follow the text's drift (gap 8): the drawn plays come from all of
     2021–26, which wrote fewer of them than 2025–26. So do aborted snaps the other way
     (0.36 a game in 2021–26).
   - **The change.**
     - `describe.py` reads the sentences before a play (linemen reporting as eligible, a
       direct snap, an aborted snap) and the game's notes after it: injuries, returns to the
       game, replay reviews and challenges with the ruling as first made, "The ruling on the
       field stands.", the timeout a lost challenge cost, a ruling assisted by replay,
       measurements, runoffs and a defensive two-point try. It writes them back.
       - `with_game_rows` adds each game's own rows. `drive_texts` joins each drive's texts
         (its plays, timeouts and notes) for the whole-drive measure.
       - `sim_details` gives each simulated game its notes: `_Timeouts` numbers the timeouts
         and keeps the challenges the team could make, `_Absences` writes injuries and
         returns and keeps players out, `_huddled` keeps eligible reports on hurried plays,
         and `_placed` puts added notes where the official text does.
       - `ball_path` and `continuity` follow the ball, with the fixes above.
       - `own_rows` and `injuries` count the rows and notes a game.
     - The engine logs who left the game after each play (`left`, from the player layer's
       `on_play`); logging it changes no draw.
     - `names.py` reads names with a two-word surname ("St. ", "Van ", "Vander ", "De ").
     - **The one change to how games play** (`models.py`). A kickoff's or a punt's pool row
       hands the engine where the other side snapped next, and a turnover where the real
       play's next snap was. Both read the real log's next event, and a timeout or the end
       of a half could come between. Now they read the next play, timeouts passed over
       (`_next_play`). A kickoff or a punt is in its pool only if a snap or a return
       touchdown came next, and a turnover followed by a timeout hands over where the next
       snap was.
       - Before: 53 of 2023–25's 8,720 kickoffs were followed by another kickoff (the half
         had ended), and their pool rows read the next half's kickoff spot (mostly the 35),
         20 of them as kept by the kicking side. 8 punts were followed by a kickoff, and 7
         of 2,008 turnovers by a timeout (these fell back to the turnover's spot).
       - Fitted on 2024–25 and played over four runs of 1,500 games: 43 of 5,599 kickoff
         rows go (11 of the 42 that read as kept by the kicking side). The kicking side
         keeps the ball after a kickoff 0.090 times a game instead of 0.104, receivers start
         past midfield 3.11% of the time instead of 3.61%, and games score 47.03 points
         instead of 47.23 (± 0.20).
     - `check.py`: `describe` prints the rows, the injuries and the ball's path.
   - **Speed and tests.**
     - `describe` takes about 9 minutes (two seeds side by side): the fit 50 seconds, the
       replays 2⅓ minutes, the names table 20 seconds, writing 30 seconds, and the
       classifier 4¼ minutes (single plays and whole drives, names left in and taken out).
     - `tests/test_describe.py`: the game's own sentences read and written back; game rows
       and drives; the ball's path (offsetting flags, a text not read through); the rows
       and injuries counted; challenges (a timeout needed, a lost one costs it, the replay
       official in the last two minutes); turnovers that read to the next snap; snaps
       aborted and lost; notes where the official text puts them; eligible reports on
       hurried plays; injuries that take players out and bring some back.
     - `tests/test_players.py`: the log names who left after each play, once, on their
       side's last play before they are gone (the game's last snap included).
     - `tests/test_scrimmage.py`: kicks and turnovers hand over where the other side snapped
       next. The test that a strong offence's catches go farther with shares of 0 now plays
       2,400 games instead of 800: the gain is about 0.9 yards (± 0.06 a run at 2,400, ±
       0.11 at 800) against its bar of 0.8, and at 800 games it fell short on some seeds
       before this step's change as well as after.
     - The full suite passes (258 tests).
   - **What's left.** The officials' rows the engine doesn't play (gap 9); teams' habits
     and the text's drift (gap 8); flags in kick formations (gap 7). Texts written from the
     log alone: about 0.15% of simulated texts and 0.13% of the writer's texts of real
     events.
5. **Play-by-play files.** Done. A simulated game is written in nflverse's columns: the
   description and every column `events_from_pbp` reads. Whatever reads real games then reads
   simulated ones. Read back, a simulated game gives its own event log again, and the game,
   drive and play classifiers score as they do on the log.

   `scrimmage/playbyplay.py` writes each simulated game as the official play-by-play's rows,
   the game's own rows ("GAME", "END QUARTER n", "END GAME") among them. There is one file a
   season, named as nflverse names its own (`play_by_play_2025.csv.gz`), so `read_pbp` and
   `load_events` read them as they are. Each row has the description and the 58 columns the
   reader takes, by nflverse's conventions:
   - `yards_gained` is the play's own yards (the log's `own_yards`; `yards` runs on to the
     next snap).
   - Kickoffs, tries and timeouts have no down. A kickoff's yard line is where it was kicked
     from, and its `posteam` is the receiving side. A timeout row has no `posteam`, only the
     side that called it (`timeout_team`).
   - Overtime's game seconds are its quarter's. `penalty_team` is the side the flag's yards
     went against, and `td_team` and `return_touchdown` the side that scored. The play types
     are nflverse's own (`play_type_nfl`: SACK, INTERCEPTION, XP_KICK, PAT2 and so on).
   - The game's own rows are as nflverse has them:
     - GAME_START with the full clock;
     - END_QUARTER at 0:00, with the score carried at the ends of the 1st and 3rd quarters;
     - END_GAME with the final score.
   - Where the log holds nothing, the text tells:
     - a kickoff's spot and length;
     - a punt's length and touchback;
     - a flag on a kick and its yards;
     - a blocked kick;
     - whether a two-point try was a run;
     - an aborted snap;
     - a lost challenge's timeout (`timeout`, `timeout_team`).

     An extra point's length is its spot + 18, as nflverse's always is.
   - The line and the coaches (`spread_line`, `total_line`, `home_coach`, `away_coach`) are the
     real game's, so `games_table` reads them too.

   `python -m scrimmage describe --out DIR` writes the files to `DIR/pbp` and reads them back
   as real games are read. It compares the log read back with the engine's, column by
   column. Then the game, drive and play classifiers of `check` tell the real games from the
   simulated ones, on the engine's log and on the files read back.

   - **Results** (two seeds; 960 games, 165,816 and 166,039 rows; 160,962 and 161,183 events
     read back). Every event comes back, in order, and every column of the log comes back
     the same but three:

     | Column | Same (seed 0 / seed 1) | Where it differs (seed 0) |
     |--------|-----------------------:|---------------------------|
     | Timeouts left (`off_to`, `def_to`) | 97.9% and 97.9% / 98.0% and 97.9% | after a lost challenge (149 in 960 games) |
     | Clock before the snap (`clock_before`) | 97.1% / 97.1% | 4,521 snaps right after a flag; 114 at a late window's edge |
     | Flag before the snap (`pre_snap`) | 99.99% / 100% | 9 of 8,353 flags |

     - The timeouts read back are exactly the log's, less the team's lost challenges earlier
       in the half. The text keeps a drawn play's lost challenge, and the reader counts its
       timeout as real ones are counted; the engine plays no challenges (gap 9).
     - The clock: the engine logs the snap after a flag as stopped, since its flag has
       already run the clock to that snap. The real log's rule (`log.clock_after`) has the
       clock restart where it ran into the flag and it isn't late in a half: 4,521 of seed
       0's 8,344 snaps after a flag. At a late window's edge (2:00 in the 2nd and 4th quarters
       and overtime, 5:00 in the 4th) the engine counts a play as late by where it ended, and
       the reader by where it started: 114 snaps (gap 10).
     - The 9 flags come from 5 real flags whose text the writer can't read whole ("Lateral
       5-White to 82-Crowder.", "ball thrown away PENALTY", "BUF 14-M.White in at QB.",
       "7-T.Hill at quarterback.", "NO 7-Hill now at QB."). Their simulated text has the flag
       without the play before it, or, for two of them, the flag from the log alone. So it
       reads as before the snap. One of them was: a false start after "NO 7-Hill now at
       QB.", which the reader doesn't read in the real text either.

     The classifiers (AUC, seed 0 / seed 1). The log is put in the files' order, so both
     sample the same games, drives and plays:

     | Level | The engine's log | The files read back | sd over folds |
     |-------|-----------------:|--------------------:|--------------:|
     | Games | 0.591 / 0.639 | 0.591 / 0.620 | 0.015 to 0.045 |
     | Drives | 0.571 / 0.573 | 0.570 / 0.569 | 0.005 to 0.010 |
     | Plays | 0.595 / 0.604 | 0.582 / 0.591 | 0.003 to 0.009 |

     Games and drives score alike. Plays score 0.013 lower on the files, and the labels the
     reader counts its own way account for all of it. Giving the engine's log the files'
     labels one at a time (seed 0) gives 0.595, then 0.594 with each play's own yards, 0.582
     with the clock before the snap, and 0.582 with the timeouts: the files' own. So the
     files carry everything the log does. On the engine's log, as `check` runs it, the play
     classifier counts the clock after a flag as a difference worth about 0.012 (gap 10).
     Seed 1's games move 0.019 with the plays' own yards (yards a play, explosive plays),
     within their sd of 0.04.
   - **Two labels the reader had wrong, for real games too.** Read back, simulated games
     showed two of the reader's rules missing cases. Both now read as the rule means, for
     real and simulated games alike:
     - A flag before the snap (`models.PRE_SNAP`) is PENALTY with nothing before it but what
       can come ahead of a snap:
       - the clock (a try's text has none);
       - the formation;
       - linemen reporting as eligible (now several, or a two-word surname);
       - a quarterback coming in;
       - a note on an injury or a player's return.

       The old rule allowed one formation and one lineman. 5,365 of 2021–26's 14,223 flags now
       read as before the snap, against 5,198:
       - 104 on tries;
       - 45 after an injury note;
       - 12 after linemen reporting;
       - 6 after a quarterback coming in.

       The engine draws its flags from these, labels and all, and its text puts notes ahead
       of a flag as the official text does. Before the fix, 69 and 82 of the two seeds' flags
       read back the other way.
     - A snap that hands the ball over stops the clock (`events_from_pbp`), a kneel on fourth
       down too. The reader had such a kneel leave the clock running: 14 times in 2021–26,
       and twice in seed 0's replay.

     Fitted on 2024–25 (70 more of 1,782 flags before the snap; 4 snaps after a kneel) and
     played over four runs of 1,500 games, games play the same within noise:

     | A game | Before | After |
     |--------|-------:|------:|
     | Points | 47.03 ± 0.23 | 47.07 ± 0.15 |
     | Plays | 123.11 ± 0.06 | 123.00 ± 0.09 |
     | Flags | 12.52 ± 0.07 | 12.44 ± 0.06 |
     | Flags logged before the snap | 3.30 ± 0.03 | 3.35 ± 0.03 |
     | Timeouts | 7.54 ± 0.04 | 7.52 ± 0.03 |
     | Field goals made | 85.8% | 85.5% |

     The refit draws other games, so step 4's text measures moved, within noise. The biggest
     move is masked sacks and scrambles, 0.530 and 0.530 to 0.514 and 0.514 (B). No word or
     pair of words in their simulated texts moved by more than four standard errors between
     the runs.
   - **The change.**
     - `scrimmage/playbyplay.py` (new): `pbp_rows` turns a log and its texts into
       play-by-play rows. `write_files` writes them, `read_back` reads them (`read_pbp`, then
       `events_from_pbp`), and `round_trip` sets a log against its files read back, column
       by column.
     - `check.py`: `describe` writes the files (to `DIR/pbp` with `--out DIR`, else to a
       temporary directory) and reads them back. It prints the round trip and the classifiers
       on the log and on the files.
     - The reader: `models.PRE_SNAP` and `events_from_pbp`'s change of possession, above.
   - **Speed and tests.**
     - `describe` takes about 10½ minutes (two seeds side by side, with the tests running
       alongside). Writing the files and reading them back take 16 seconds, and the
       classifiers on the log and the files 31.
     - `tests/test_playbyplay.py` (new): a game of 22 events written in nflverse's columns
       and read back as its log, refusing texts that aren't the log's. The game has:
       - kickoffs, a timeout and a lost challenge;
       - a flag after a play and one before the snap;
       - punts with a flag and with a touchback;
       - a pick-six, a two-point run and a blocked field goal;
       - a kneel, a spike and overtime;
       - its line and coaches.
     - `tests/test_scrimmage.py`: 40 simulated games read back from their files give their
       log, but for the timeouts (exactly the lost challenges) and the clock before the snap
       (after a flag, and at a late window's edge). The classifiers' features of the files
       are the log's with those labels and each play's own yards.
     - The full suite passes (262 tests).
   - **What's left.** Gap 10 holds the engine's own conventions the files show:
     - the clock after a flag;
     - a snap's yards to the next snap;
     - spikes logged as huddled;
     - field goals priced a yard shorter than nflverse counts them.

     The officials' rows the engine doesn't play are gap 9, kicks gap 7, and players' own
     habits gap 8. Two real flags' notes are still unread ("B.Hart reports as eligible." and
     "NO 7-Hill now at QB.").

     With this step phase 5 is done. Every simulated event reads in the official style, with
     its players' names and the game's own rows. Every simulated game is a play-by-play file
     in nflverse's columns that reads back as its own log. Telling the writer's text of real
     events from simulated ones (B), the text classifier scores:
     - by kind of event, 0.52 to 0.58 with names in and 0.50 to 0.55 with them taken out;
     - on whole drives, 0.57 to 0.58 and 0.56 to 0.57.

     What's left is gaps 7 to 10.

### Phase 6: the opponent field (done)

Phases 1 to 5 made the games real; this phase checks the other half of a contest, the
opponents. The weekly run grades every lineup against a simulated field of 118,849 opponents
(`ffsim/field.py`). Each opponent's lineup is drawn around ETR's projected ownership, shaken by
how far that projection usually misses. The field is made of four kinds of entrant (one entry,
2–19, 20–149 and 150), each with its own stacking and its own share of optimizer-style lineups.
It was fitted on the four November Flea Flickers (the kinds of entrant on 8 and 15 November,
their stacking on all four) and hasn't been checked on a contest since. This phase measures it
against real fields it wasn't fitted on, as phases 1 to 5 measured games: whether a classifier
can tell a real lineup from a simulated one, and whether a lineup wins the same against each.
It changes ffsim's field, not Scrimmage.

The data are the standings DraftKings lets entrants download: every entry's lineup, and every
player's ownership and points. They're kept in `data/raw/contests/`, not committed, since they
hold entrants' usernames. This container holds two:
- 6 December, final;
- 13 December at 1:35 pm ET. The players of games not yet started still read "LOCKED" there, a
  fifth of all roster spots, and their ownership isn't listed.

The four November standings the field was fitted on aren't here. Each week added, the final
13 December standings among them, lets every step be fitted on some weeks and checked on the
others.

Measured with `ffsim field-check` (step 1). It takes each week with standings and the
projections as they stood at lock. It builds the field as the weekly run does, from the
projected ownership and its four shaken versions, and again from the real ownership, to tell
the builder's misses from ETR's. Then it compares:

- how lineups are built, by kind of entrant: stack shapes and bring-backs, players from one team
  and from one game, running backs with their quarterback and their defense, the flex, salary
  left, each lineup's projection and ownership, and duplicates;
- a classifier (gradient-boosted trees, each real entrant's lineups kept in one fold) that tries
  to tell a real lineup from a simulated one, by kind of entrant, with the players named and
  with only each lineup's shape, and what gives the simulated ones away;
- what the field is for. Both fields are scored on the week's real points and on the same
  simulated slates: the cash line, the top 1% and 0.1%, and the winning score. Then a fixed set
  of lineups (the user's entries and a sample of real ones) is graded against the real field
  and against the simulated one on those slates: ROI, top-1% rate and duplicates. Matching here
  is what counts; the rest says why it doesn't.

The phase has five steps, fixed now. What the measure shows beyond them goes to the known gaps.

1. **The real fields, and the measure.** Done. The standings of 6 December (final) and 13
   December (at 1:35 pm ET) are in `data/raw/contests/`. Each has the projections at lock
   (`data/raw/projections/2026-12-06_v13.csv` and `2026-12-13_v5.csv`) and the entries export
   that holds the contest. `ffsim field-check` measures a week as above (`ffsim/fieldcheck.py`).
   It refuses the 13 December standings: a fifth of their roster spots read LOCKED, in 84% of
   lineups. So this step's numbers are 6 December's alone.

   The 6 December field holds 118,707 lineups, the user's 150 among them, from 22,500
   entrants. Single entries are 11.3% of the lineups, 2–19 27.6%, 20–149 21.5% and 150 39.6% (the
   simulated field: 12.9%, 27.5%, 21.5% and 38.2%). 76 players the standings name aren't in the
   projections at lock, in 0.8% of lineups (1.9% of single entries'). The entries export gives
   their team and salary; the simulated fields don't use them.

   - **Results.**
     - The classifier (AUC; 25,000 lineups of each, each real entrant's lineups in one fold; sd
       over folds 0.004 to 0.006). By kind, each lineup's shape alone:

       | The simulated field | Shape | Named | 1 entry | 2–19 | 20–149 | 150 |
       |---------------------|------:|------:|--------:|-----:|-------:|----:|
       | From the projected ownership (the weekly run's) | 0.787 | 0.808 | 0.874 | 0.850 | 0.773 | 0.721 |
       | From the real ownership | 0.678 | 0.722 | 0.661 | 0.675 | 0.683 | 0.684 |

       A field the builder drew itself scores 0.51 to 0.53 against another (the test below).
       The weekly run's field is easy to tell from the real one. ETR's ownership misses give
       away about half of it (0.79 to 0.68 when the field is built from the real ownership),
       and how lineups are built the rest. Single entries and 2–19 are told apart most easily.
       Feature by feature, real lineups hold a less-owned player (0.436 on the lowest projected
       ownership), less projected ownership in all (0.453), less salary left (0.466), fewer
       bring-backs (0.466) and fewer players from one game (0.476).
     - How lineups are built (percent of lineups, unless noted):

       | A lineup | Real | Projected ownership | Real ownership |
       |----------|-----:|--------------------:|---------------:|
       | QB with no pass catcher | 12.7 | 14.7 | 13.5 |
       | QB with 2 pass catchers | 36.0 | 31.9 | 32.1 |
       | QB with 3 or more | 2.8 | 6.4 | 5.2 |
       | Stacks with a bring-back (% of stacks) | 36.4 | 40.0 | 38.8 |
       | QB with the opposing RB | 22.8 | 25.9 | 23.7 |
       | 4 or more from one team | 7.2 | 12.1 | 11.0 |
       | 5 or more from one game | 9.0 | 12.6 | 11.5 |
       | Flex is a TE | 22.5 | 18.4 | 22.9 |
       | No salary left | 51.3 | 46.6 | 46.3 |
       | $500 or more left | 4.7 | 7.1 | 6.9 |
       | Salary left, average | $111 | $141 | $142 |
       | Projection, sd | 7.1 | 5.9 | 6.3 |
       | Projection, 1st percentile | 111.5 | 117.2 | 115.4 |
       | Projected ownership (sum of logs), sd | 3.75 | 2.96 | 3.38 |
       | Shares its lineup with another entry | 5.8 | 3.0 | 3.0 |
       | In a group of 5 or more | 1.1 | 0.2 | 0.3 |
       | Real points, average | 121.4 | 123.2 | 121.4 |

       The four shaken fields average about as the projected one. By kind:
       - 20–149 and 150 entries put four or more players from one team in 8.5% and 7.7% of
         lineups (simulated 14.6% and 14.8%), and three pass catchers with the QB in 3.4% and
         3.5% (8.2% and 8.3%).
       - Single entries pair the QB with the opposing RB in 13.2% of lineups (simulated 24.2%).
         They play someone against the lineup's own defense in 12.3% (6.7%), 2–19 in 10.5%
         (6.8%) and 150 in 3.9% (6.1%).
       - Every real kind leaves $107 to $113 on average; every simulated one $138 to $145.
       - Single entries and 2–19 reach lower: their projections' 1st percentile is 108.8 and
         108.9 (simulated 115.1 and 115.9).
       - Every kind shares its lineup more than the field does: 2.3% of single entries (0.9%),
         5.9% of 2–19 (2.2%), 7.2% of 20–149 (3.9%) and 6.0% of 150 (3.7%).
     - Ownership. Players' share of the projected field against the real one: Gibbs 27.6%
       against 35.0%, Jacobs 18.5% against 11.8%, Addison 12.2% against 6.7%, Jefferson 16.9%
       against 11.9%, the Dolphins defense 0.8% against 5.2%, Diggs 2.2% against 6.2%. Built
       from the real ownership, the field matches each of them within a point, so the builder
       hits the ownership it is given. That field also takes back the flex TE and the
       real points. What it doesn't take back (stacks, salary, the spread of projections and
       duplicates) is the builder's.
     - Payout lines. On the week's real points:

       | Field | First | Top 0.1% | Top 1% | Cash line |
       |-------|------:|---------:|-------:|----------:|
       | Real | 213.8 | 190.4 | 173.4 | 138.6 |
       | Projected ownership | 226.5 | 192.9 | 176.2 | 140.5 |
       | Real ownership | 218.8 | 191.6 | 174.3 | 138.2 |
       | The four shaken fields | 214.5 to 227.7 | 190.2 to 196.1 | 173.4 to 178.7 | 138.0 to 142.5 |

       Over 10,000 simulated slates the projected field's lines run 0.4 points above the real
       field's at every line. The gap's sd is 2.3 to 2.5 points (7.1 for first place) and the
       lines' correlation 0.99 (0.93 for first). The real-ownership field's lines run 0.3 to 0.6
       below (the cash line's gap sd 0.5), and the shaken fields' within 0.7 either way (gap sd
       2.6 to 3.6 at the cash line). So over the slates the simulated fields' lines sit on the
       real field's. This week's real points (the cash line 1.9 above, first 12.7) are within
       the spread from slate to slate.
     - Grading. The user's 150 entries and 500 real lineups of each kind are graded against
       the real field (less those lineups) and the simulated ones, on the same 10,000 slates.
       The weekly grading is `ffsim week`'s: the four shaken fields, prizes calibrated to the
       rake.

       | | Your entries | Real, 1 entry | Real, 2–19 | Real, 20–149 | Real, 150 | All real |
       |-|-------------:|--------------:|-----------:|-------------:|----------:|---------:|
       | ROI (%), real field | −13.8 | −39.8 | −31.6 | −12.3 | +8.3 | −18.9 |
       | ROI (%), weekly grading | −14.1 | −35.8 | −29.7 | −10.2 | +7.0 | −17.2 |
       | ROI (%), projected ownership | −17.3 | −37.1 | −31.6 | −8.3 | +7.0 | −17.5 |
       | ROI (%), real ownership | −7.3 | −35.5 | −29.1 | −2.3 | +20.0 | −11.7 |
       | Rank correlation, weekly grading | 0.82 | 0.93 | 0.88 | 0.84 | 0.85 | 0.89 |
       | Opponents level a slate, real field | 0.014 | 0.084 | 0.173 | 0.593 | 0.092 | 0.236 |
       | Opponents level a slate, weekly grading | 0.033 | 0.012 | 0.018 | 0.046 | 0.042 | 0.029 |

       The weekly grading ranks lineups about as the real field does (rank correlation 0.89
       for the real lineups, 0.82 for the user's). Its ROIs run 1.7 points high for the real
       lineups (4.0 for single entries) and match the user's (top 1% 1.00% against 0.92%). But real lineups meet eight times as many opponents level
       with them (0.236 a slate against 0.029). Most are copies of their own lineup (0.22 on
       average), which the simulated fields make too few of. The user's entries have no copies
       in the real field. The real-ownership field, its lines lower and its copies fewer, is
       easier than the real one by 7 points of ROI.
   - **The change.**
     - `ffsim/fieldcheck.py` (new):
       - `load_week` puts a contest's standings on its week's slate. The slate is the
         projections at lock, plus the entries export's players for anyone they leave out
         (team, opponent and salary; no projection or projected ownership). It marks each
         entry's kind of entrant and the user's own entries (the export's entry IDs).
         `week_files` finds the projections (the date's last version) and the export.
       - `lineup_table` measures each lineup:
         - pass catchers with and against its QB;
         - running backs with the QB and with their defense;
         - the most players from one team and from one game, and the games;
         - the flex, the salary left and the projection;
         - the ownership, projected and real (sum of logs, and the lowest);
         - its copies and its real points.

         `construction` tables them by kind.
       - `classify`: gradient-boosted trees, 5 folds, each real entrant in one fold. It reads
         the lineup's shape alone, and again with every player in at least 0.2% of lineups.
       - `payout_lines` and `compare_lines`: each field's first, top 0.1%, top 1% and cash
         scores on each slate.
       - `grade_both` grades a set of lineups against the real field (less the set itself),
         the weekly grading (`grade_lineups`, as `ffsim week`) and each simulated field.
         `check_week` runs them all.
     - `ffsim field-check` (`cli.py`) takes one or more standings files, prints the tables and
       saves them (`out/field_check/WEEK/`).
   - **Speed and tests.**
     - 6 December took 15½ minutes, with the tests running alongside. 8½ of them built the
       fields; the four shaken ones and the calibration lineups are kept for the next run
       (`out/.field_cache`).
     - `tests/test_fieldcheck.py` (new, 4 tests):
       - a made-up week read onto its slate: every lineup back, a player only the standings
         name placed from the export, the kinds, the user's entries, LOCKED standings refused;
       - two hand-built lineups measured;
       - payout lines as the field's order statistics;
       - a field the builder drew itself as a made-up contest's real one. The classifier
         can't tell it (shape AUC between 0.42 and 0.58, every feature within 0.06 of 0.5) and
         stacks match. The payout lines move together (correlation above 0.85, 0.98 for the
         cash line; gaps within 1.5 and 2 points), and the gradings rank alike (above 0.7).
         Two seeds scored 0.53 and 0.51.
     - The full suite passes (266 tests).
   - **What's left.** For the steps:
     - Step 2: ETR's ownership misses (half the classifier's edge, the players above, the
       flex TE and the real points), and whether the shaken fields spread as the misses do.
       Their cash lines on the real points ran from 138.0 to 142.5; the real one was 138.6.
     - Step 3: too many big stacks. Three pass catchers with the QB come 2.3 times as often
       as in the real field, four from one team 1.7 times and five from one game 1.4 times.
       Bring-backs and the QB with the opposing RB are too common, and the single entries'
       habits are missing (the opposing RB less, their own defense against their players
       more).
     - Step 4: the salary left ($141 against $111), the narrow spread of projections and
       ownership (the weakest lineups of single entries and 2–19), and duplicates (half the
       real share of lineups, an eighth of the opponents level).
     - Step 5: the same lineup in one entrant's set, which the duplicates above include.

     Each step needs more weeks: the final 13 December standings, the four November ones the
     field was fitted on, and the weeks after. With one week, every number above is one
     week's.
2. **Ownership as projected.** Done. The shaken versions the weekly run grades against now
   draw ETR's misses as 6 and 13 December had them. Each player misses on their own, more
   widely below 1.7% than November's fit had it, and each game splits between its two
   sides. `ffsim field-check` now measures the ownership first, beside the shaken versions,
   and fits the shaking on every week it's given. Standings downloaded before the last game
   give the ownership of the games that had started (`--ownership-only`). 13 December's list
   every player of the 1 pm games (249 of the slate's 336, those no one played at 0.00%) and
   no lineups.

   A player's miss is log(real / projected). The projected ownership is the one the field
   builder aims at (each position filling its roster spots), and 0.1 is added to both so a
   player no one played counts. The spreads and the fit leave out players projected under
   0.5%, whose misses are mostly that 0.1; they're counted on their own below. Where two
   figures are given, 6 December's comes first.

   - **Results.**
     - The misses by projected ownership, beside 300 shaken versions of the projected
       ownership, drawn as the weekly run draws its four (the spread is the sd):

       | Projected | Players | Real lean | Real spread | Shaken spread, step 1 | Shaken spread, now |
       |-----------|--------:|----------:|------------:|----------------------:|-------------------:|
       | 0.5–1.7% | 46, 35 | +0.16, +0.11 | 0.62, 0.72 | 0.45, 0.44 | 0.55, 0.56 |
       | 1.7–4.3% | 30, 18 | −0.02, −0.05 | 0.41, 0.56 | 0.42, 0.42 | 0.42, 0.42 |
       | 4.3–8.5% | 31, 19 | −0.04, −0.01 | 0.30, 0.36 | 0.34, 0.34 | 0.33, 0.33 |
       | 8.5–16% | 20, 18 | −0.12, −0.16 | 0.27, 0.24 | 0.27, 0.26 | 0.27, 0.26 |
       | 16–35% | 16, 10 | −0.09, −0.07 | 0.19, 0.21 | 0.20, 0.19 | 0.21, 0.21 |

       From 1.7% up the misses were as November's fit had them. Below it they were wider. At
       0.5–1.7% the real spread sat at the top of step 1's shaken versions (the 99.7th and
       100th percentile). Now it sits at the 88th on 6 December and still beyond every
       version on 13 December, whose misses at 1.7–4.3% were wide too (the 97th).
     - A lean. Players at 0.5–1.7% came in above their projection (+0.16 and +0.11), those at
       8.5–16% below it (−0.12 and −0.16). Over everyone at 1% or more, the slope on log
       projected ownership is slight (−0.05 and −0.02), inside the shaken versions' range.
       - Players projected under 0.5% (164 and 148) were twice as owned as projected. Their
         ownership adds up to 8.4 and 10.9 of them in every 100 lineups as projected, and 16.1
         and 23.0 in the field. On 6 December one sat in 26% of single entries' lineups, 22%
         of 2–19's, 13% of 20–149's and 7% of 150's. They belong to the weakest builders,
         not a miss every entrant shares.
       - A few players a week came from under 1% to 2% or more. On 6 December: the Dolphins
         defense, 0.7% to 5.2%, and Cam Ward, 0.6% to 2.6%. On 13 December: KC Concepcion,
         0.8% to 6.9%; Saquon Barkley, 0.9% to 5.7%; Shedeur Sanders, 0.9% to 4.4%; Mike
         Gesicki, 0.1% to 2.7%.
     - By position, salary and projected points per $1,000, only value leaned both weeks.
       The quarter of players with the fewest points per $1,000 came in above their
       projection (+0.09 and +0.11), the quarter with the most below it (−0.08 and −0.06).
       - Quarterbacks, pass catchers and defenses missed more widely than step 1's shaking
         had them: 0.42 to 0.53 on 6 December and 0.46 to 0.59 on 13 December, against 0.38
         to 0.39. They're now 0.39 to 0.45.
       - Running backs missed as the shaking has them on 6 December (0.36 against 0.34), and
         twice as widely on 13 December (0.67 against 0.31).
     - How the misses go together (sd over teams or games; in brackets, the real one's
       percentile among the shaken versions):

       | | 6 Dec, real | Step 1 | Now | 13 Dec, real | Step 1 | Now |
       |-|------------:|-------:|----:|-------------:|-------:|----:|
       | A team's players | 0.21 | 0.14 (99.7) | 0.17 (88) | 0.29 | 0.15 (100) | 0.18 (99) |
       | A game's players | 0.09 | 0.10 (43) | 0.10 (37) | 0.15 | 0.10 (94) | 0.10 (96) |
       | A game's two sides (the log-odds of one side's share) | 0.25 | 0.20 (89) | 0.28 (39) | 0.49 | 0.21 (100) | 0.28 (99.7) |

       Over the 40 teams of both weeks, a team's quarterback, pass catchers and defense miss
       together (correlations 0.26 to 0.39); its running backs hardly do (0.05 to 0.20). A
       game's two sides miss against each other (−0.3 over 20 games): the field crowds into
       one side and leaves the other. Cleveland on 13 December is the extreme. Its players
       took 45% of roster spots against 18% projected (2.4 times), and Atlanta's 28%
       against 38%.
     - The fit. Maximum likelihood, on the players at 0.5% or more, with each week's mean
       miss and a lean fitted alongside. Each player has a miss of their own, its sd
       log-linear in projected ownership. On top, a split of each game between its two
       sides: a draw of the game's own, added for one side's quarterback, pass catchers and
       defense and taken away for the other's. What else was tried:
       - A game's own miss (all its players together) fitted to nothing.
       - A team's own (running backs aside) came out as the split: the two teams' parts
         correlated −0.86 and −1.0.
       - Running backs in the split fit 6 December a little worse and 13 December better
         (the split's gain in log-likelihood 1.38 against 1.43, and 4.46 against 3.81).
         They're left out until more weeks say.
       - Without the defenses the split gains 0.75 over both weeks; with pass catchers
         alone, nothing.

       | Projected | 0.7% | 1.7% | 4.3% | 8.5% | 16% | 35% |
       |-----------|-----:|-----:|-----:|-----:|----:|----:|
       | Each player's own miss (sd) | 0.70 | 0.50 | 0.35 | 0.27 | 0.21 | 0.16 |
       | Fitted without the split | 0.73 | 0.53 | 0.37 | 0.29 | 0.23 | 0.17 |
       | November's fit (step 1's shaking) | | 0.50 | 0.40 | 0.31 | 0.24 | 0.17 |

       The split's sd is 0.15 (0.11 on 6 December alone, 0.20 on 13 December). It adds 5.3 to
       the log-likelihood for one parameter (p about 0.001; 1.4 and 3.8 week by week).
       Fitted without it, the spreads are November's within 0.03 from 1.7% up. The fit is
       the new `field.ownership_error`.
     - The weekly run's fields on 6 December, with the new shaking (seed 1; step 1's
       in brackets):
       - The four shaken fields:
         - QB with no pass catcher: 14.0% of lineups (15.2; real 12.7);
         - three or more pass catchers: 4.8% (5.7; real 2.8);
         - four or more from one team: 10.5% (10.9; real 7.2);
         - lineups shared with another entry: 3.2% (3.7; real 5.8).
       - Their cash lines on the real points run 138.7 to 141.8 (138.0 to 142.5; real
         138.6). Over the slates their lines sit as before: gaps −0.4 to +0.2, and sd 2.6
         to 3.6 at the cash line.
       - The classifier, which reads the fields from the projected and the real ownership,
         is unchanged.
     - Grading, with either shaking at three seeds of the shaken versions (1, as in step 1,
       then 2 and 3): the same lineups on the same 10,000 slates, the real field's grades
       step 1's. ROIs and rank correlations (with the real field's grades) are the three
       seeds' averages.

       | | Your entries | Real, 1 entry | Real, 2–19 | Real, 20–149 | Real, 150 | All real |
       |-|-------------:|--------------:|-----------:|-------------:|----------:|---------:|
       | ROI (%), real field | −13.8 | −39.8 | −31.6 | −12.3 | +8.3 | −18.9 |
       | ROI (%), weekly grading, step 1's shaking | −13.6 | −37.9 | −28.3 | −8.5 | +8.4 | −16.6 |
       | ROI (%), weekly grading, now | −15.7 | −38.2 | −29.9 | −7.9 | +8.2 | −17.0 |
       | Its sd from seed to seed, step 1's | 0.5 | 1.9 | 1.2 | 1.5 | 1.4 | 0.5 |
       | Its sd from seed to seed, now | 4.0 | 3.6 | 1.0 | 2.2 | 4.5 | 2.8 |
       | Rank correlation, step 1's | 0.80 | 0.93 | 0.89 | 0.81 | 0.84 | 0.886 |
       | Rank correlation, now | 0.83 | 0.93 | 0.89 | 0.84 | 0.83 | 0.888 |
       | Rank correlation, the three seeds' grades averaged, step 1's | 0.82 | | | | | 0.901 |
       | Rank correlation, the three seeds' grades averaged, now | 0.86 | | | | | 0.902 |

       - The new shaking ranks lineups as step 1's did, the user's a little better (0.81 to
         0.85 by seed, against 0.79 to 0.82).
       - Its ROIs average what step 1's did, but swing more with the draw of the four
         shaken versions. The user's entries graded −19.0, −17.0 and −11.2 at the three
         seeds. A game's split moves a whole stack at once, and four draws of it are few.
         Prizes are divided by 1.14 on average (1.11 to 1.16; step 1's 1.12, 1.09 to 1.13):
         typical lineups gain a little more from the wider shaking. That isn't what swings.
         Seeds 1 and 3 divide by the same and grade the user's entries 8 points apart.
       - Graded against twelve versions (the three seeds' grades averaged), lineups rank
         better than against four, with either shaking.
   - **The change.**
     - `ffsim/field.py`: `shaken_ownership` adds the split. Each game draws one shift (sd
       `game_split_sd`), added for one side's quarterback, pass catchers and defense and
       taken away for the other's (`game_sides` gives each player's game and side). Without
       `game_split_sd`, a version is drawn as before, draw for draw.
     - `ffsim/settings.py`: `field.ownership_error` is the fit above. It has the spreads with
       a point at 0.7%, `game_split_sd` 0.15 and `split_positions`.
     - `ffsim/fieldcheck.py`:
       - `ownership_table`: each player whose real ownership is known, with their projected
         ownership as given and as the builder aims at it, the real one and the miss.
       - `ownership_misses`: the tables above, beside 300 shaken versions. By level; by
         position, salary and points per $1,000; how a team's or a game's players miss
         together; the players projected under 0.5%; the biggest misses.
       - `fit_ownership_error`: the fit above, over any number of weeks. The split's
         covariance is solved with the Woodbury identity, so a fit takes well under a second.
       - `load_week(partial=True)` reads standings with LOCKED players: the ownership of the
         games that had started, and no lineups. Without it such standings are refused, as
         before.
       - `check_week` measures the ownership first.
     - `ffsim field-check` prints the ownership tables first and saves them
       (`ownership_*.csv`). `--ownership-only` measures the ownership alone, from standings
       downloaded at any time. Given more than one week, it fits the shaking on them all and
       on each, beside the settings now, and saves the fit (`ownership_fit.json`).
   - **Speed and tests.**
     - The ownership measure takes about 2 seconds a week, after 3 to read the standings.
       `--ownership-only` on both weeks, with the fits, takes 10 seconds.
     - `tests/test_fieldcheck.py`, 5 new tests (9 in all):
       - Standings from before the last game: the started games' ownership is read, the rest
         is unknown, and there are no lineups.
       - The split. Without it, a shaken version is drawn as before. With the split alone,
         each game's two sides move by equal and opposite amounts at the sd set, totals are
         kept and running backs don't move.
       - The fit finds the misses it was given: 8 made-up weeks of 14 games, the spreads
         within 10% and the split within 0.04. Where no split was given, it finds none.
       - A shaken version taken as the real ownership sits among the versions: over 12
         draws, its percentiles average between 25 and 75.
       - `field-check --ownership-only` on two made-up weeks, one downloaded before its last
         game: the tables and the fit are saved.
     - The full suite passes (271 tests).
   - **What's left.**
     - 13 December was wilder than the fitted shaking. Its lowest level, its teams and its
       splits all sat at the top of the shaken versions (the 99th to 100th percentile), and
       Cleveland's split was about 4 sd. Its final standings say the same: the 94th to 100th
       percentile for the lowest level, the teams, the games and the splits. More weeks will
       say whether such weeks are the usual: a heavier tail than the normal's, or a split
       that changes from week to week.
     - The players projected under 0.5%, twice as owned as projected and mostly in casual
       entrants' lineups: step 4 (the weakest lineups).
     - The leans (the low end up, 8.5–16% down, poor value up) are left out of the shaking,
       which draws misses around ETR's projection. With more weeks: whether to move the
       projected ownership itself.
     - Running backs missed as the rest on 6 December and twice as widely on 13 December.
       They stay out of the split, with no spread of their own, until more weeks say.
     - The ROIs swing more with the draw of the four shaken versions, and twelve versions
       rank better than four. More versions (`field.ownership_scenarios`) would steady both,
       at more time building fields.
     - Refit on every week added (`ffsim field-check --ownership-only` on all the standings).
       On the final 6 and 13 December standings together (274 players, 23 games), the fit
       lands within 0.01 of the settings at every level, with a split of 0.14 against 0.15.
       Each week's own fit scored the other week's misses worse than the settings do (by 2.2
       and 1.6 in log-likelihood), and the fit on both beat the settings by 0.06 over both.
       So the settings stay. Next: the four November standings and the weeks after.
3. **Stacks, games and pairs.** Done. The opponent field is now drawn one pick at a time, each
   pick leaning toward or away from the players already in, with each kind of entrant's own
   weights. Fitted on 6 December, it puts players together as that week's real field did.
   On 13 December's early games, which it wasn't fitted on, it halves the old builder's
   misses.

   `ffsim field-check` now measures pairs. Every pair of slate players is typed by how the two
   stand to each other: a quarterback and his own pass catcher, a running back and the opposing
   pass catcher, a player facing the lineup's defense, two players of different games, and so
   on. A type's lift is how much more often its pairs share a lineup than their players'
   ownership alone would give: the share of lineups holding both, summed over its pairs,
   against the product of the two players' shares (1: as often). Four types are measured again
   away from the quarterback's game ("another game"): two players of a game other than the
   lineup quarterback's, against what their ownership gives in the lineups whose quarterback
   plays elsewhere. That's building around a second game. The command also measures each
   quarterback's stack shapes and the most players from one game. Figures are 6 December's
   unless said: the real field against the fields built from the projected ownership (the
   weekly run's main field) and from the real ownership. "Before" is step 2's builder, "now"
   this step's.

   - **Results.**
     - Pairs by type (lift):

       | Pair | Real pairs a lineup | Real | Projected, before | Now | Real ownership, before | Now |
       |------|--------------------:|-----:|------------------:|----:|-----------------------:|----:|
       | QB + own pass catcher | 1.29 | 4.21 | 4.12 | 4.08 | 4.22 | 4.21 |
       | RB + opposing pass catcher | 0.79 | 1.23 | 1.14 | 1.20 | 1.11 | 1.18 |
       | Pass catchers facing each other | 0.76 | 1.37 | 1.26 | 1.29 | 1.28 | 1.33 |
       | RB + own pass catcher | 0.60 | 0.89 | 1.06 | 0.91 | 1.04 | 0.89 |
       | Two pass catchers of one team | 0.59 | 1.51 | 1.71 | 1.46 | 1.72 | 1.50 |
       | QB + opposing pass catcher | 0.38 | 1.56 | 1.78 | 1.46 | 1.85 | 1.54 |
       | QB + opposing RB | 0.23 | 1.46 | 1.56 | 1.48 | 1.54 | 1.47 |
       | Pass catcher + own defense | 0.17 | 0.91 | 0.98 | 0.90 | 0.99 | 0.90 |
       | QB + own RB | 0.17 | 1.18 | 1.20 | 1.20 | 1.15 | 1.14 |
       | RB + own defense | 0.16 | 1.61 | 1.54 | 1.57 | 1.56 | 1.58 |
       | RBs facing each other | 0.11 | 0.67 | 0.61 | 0.66 | 0.61 | 0.66 |
       | A player facing the defense | 0.08 | 0.32 | 0.26 | 0.33 | 0.26 | 0.33 |
       | QB + own defense | 0.05 | 0.96 | 1.00 | 0.93 | 1.02 | 0.95 |
       | QB facing the defense | 0.004 | 0.12 | 0.23 | 0.13 | 0.24 | 0.13 |
       | Another game: RB + opposing pass catcher | 0.38 | 0.71 | 0.57 | 0.70 | 0.59 | 0.72 |
       | Another game: pass catchers facing each other | 0.24 | 0.51 | 0.35 | 0.49 | 0.36 | 0.51 |
       | Another game: two pass catchers of one team | 0.11 | 0.34 | 0.39 | 0.34 | 0.39 | 0.34 |
       | Another game: RBs facing each other | 0.09 | 0.60 | 0.55 | 0.61 | 0.57 | 0.63 |
       | Players of different games | 30.6 | 0.873 | 0.867 | 0.873 | 0.869 | 0.875 |

       The old builder put the quarterback's game together too tightly: two of his pass
       catchers (1.72 against 1.51), his opponent's with him (1.85 against 1.56), a running
       back with his own pass catcher (1.04 against 0.89). Away from his game it was the other
       way. Real lineups build a second game, both sides of it (0.51 against 0.36), which the
       old builder drew about as chance would.
     - By kind, the habits part most at the two ends. Lift, real / before / now, from the real
       ownership, single entries and then 150 entries:
       - the defense with its quarterback: 1.54 / 1.00 / 1.51 and 0.58 / 1.01 / 0.55;
       - a player facing the defense: 0.53 / 0.25 / 0.54 and 0.18 / 0.26 / 0.18;
       - the QB with the opposing RB: 1.14 / 1.61 / 1.15 and 1.52 / 1.49 / 1.49;
       - pass catchers facing each other in another game: 0.66 / 0.54 / 0.68 and 0.44 / 0.31
         / 0.43.

       Single entries play their defense with its offense, and against their own players,
       more than chance would; 150-entry players less.
     - How lineups are built (percent of lineups, unless noted):

       | A lineup | Real | Projected, before | Now | Real ownership, before | Now |
       |----------|-----:|------------------:|----:|-----------------------:|----:|
       | QB with no pass catcher | 12.7 | 14.7 | 14.3 | 13.5 | 13.0 |
       | QB with 2 pass catchers | 36.0 | 31.9 | 35.9 | 32.1 | 35.7 |
       | QB with 3 or more | 2.8 | 6.4 | 3.6 | 5.2 | 2.8 |
       | Stacks with a bring-back (% of stacks) | 36.4 | 40.0 | 38.3 | 38.8 | 36.9 |
       | Stacks with two bring-backs (% of stacks) | 3.1 | 6.7 | 3.9 | 5.7 | 3.2 |
       | A QB alone with an opposing pass catcher (% of QBs alone) | 21.6 | 38.9 | 17.2 | 39.6 | 17.7 |
       | QB with the opposing RB | 22.8 | 25.9 | 24.6 | 23.7 | 22.4 |
       | RB with his own pass catcher | 44.9 | 48.0 | 43.3 | 50.8 | 45.7 |
       | A player facing the defense | 7.1 | 6.4 | 7.7 | 6.4 | 7.7 |
       | Defense facing the QB | 0.39 | 0.78 | 0.47 | 0.78 | 0.44 |
       | 4 or more from one team | 7.2 | 12.1 | 9.2 | 11.0 | 8.2 |
       | 5 or more from one game | 9.0 | 12.6 | 9.8 | 11.5 | 8.8 |
       | 3 or more from a game other than the QB's | 11.3 | 9.3 | 10.9 | 10.3 | 12.0 |
       | Both sides of a game other than the QB's | 50.5 | 40.7 | 49.3 | 41.8 | 50.5 |

       Built from the real ownership, the field now matches each kind's stack shapes, pairs
       and games. Each kind's 17 statistics the fit aims at are 1–3% from the real ones on
       average; the furthest, single entries' three pass catchers, is 12% off. From the
       projected ownership the field misses a little more: ETR's misses move whole stacks.
     - Quarterback by quarterback. Over the 17 in 1% or more of real lineups, the real-ownership
       field's gap from the real one, weighted by each one's share: three or more pass catchers
       2.8 points before, 0.9 now; two 6.7 and 6.5; none 3.9 and 3.8; a bring-back 5.6 and
       5.7. The field's shapes are right now, each QB's no better. Real entrants doubled up
       Jordan Love 38% of the time (the field 30%) and Joe Milton 25% (33%).
     - Pair by pair, over the pairs whose ownership alone puts them together in 0.2% of
       lineups or more, the log lifts correlate with the real ones 0.84 and 0.85 before, 0.84
       and 0.86 now. The pairs left furthest off are about players, not types. Chalk running
       backs go together more in real lineups (Bijan Robinson with Jahmyr Gibbs: 8.1% against
       6.2%; Gibbs with Bucky Irving: 10.0% against 8.2%), and a few QBs' stacks part either
       way (Joe Milton with Makai Lemon: 6.8% against 8.6%; Kirk Cousins with Justin
       Jefferson: 4.9% against 3.7%).
     - The most from one game (percent of lineups; real / before / now, real ownership): five
       7.7 / 9.8 / 7.8, six or more 1.2 / 1.7 / 0.9. From a game other than the QB's: three
       10.0 / 9.6 / 11.0, four or more 1.3 / 0.7 / 1.0.
     - 13 December, which the fit didn't see. Its standings are from 1:35 pm, so its lineups
       are compared on the 1 pm games: the 83% whose quarterback played then, with the later
       players masked alike in the simulated ones. Both builders' fields are from ETR's
       projected ownership, 80,000 lineups each. The average miss over the 17 statistics,
       |log(simulated / real)|:

       | | All | 1 entry | 2–19 | 20–149 | 150 |
       |-|----:|--------:|-----:|-------:|----:|
       | Before | 0.247 | 0.196 | 0.225 | 0.247 | 0.504 |
       | Now | 0.128 | 0.101 | 0.108 | 0.117 | 0.205 |

       - Three pass catchers, as a share of stacks of two or more: 7.0% real, 16.0% before,
         9.0% now. Both sides of a second game (pass catchers, lift): 0.37, 0.24, 0.37.
       - Worse now: a player facing the defense (lift 0.28 real, 0.29 before, 0.37 now; each
         kind 13–46% too high), and the defense with its QB in 20–149 lineups (1.04, 1.01,
         0.82).
       - The 150-entry players are still furthest off. The QB facing the defense: lift 0.03
         real, 0.20 before, 0.06 now. Two bring-backs: 8.3% of stacks with one real, 25.1%
         before, 14.1% now.
     - The classifier (AUC). This step's new features, which the shape reads, put before's at
       0.791 and 0.686 (step 1's 0.787 and 0.678):

       | The simulated field | Shape | Named | 1 entry | 2–19 | 20–149 | 150 |
       |---------------------|------:|------:|--------:|-----:|-------:|----:|
       | Projected ownership, before | 0.791 | 0.811 | 0.875 | 0.852 | 0.779 | 0.727 |
       | Projected ownership, now | 0.780 | 0.802 | 0.874 | 0.852 | 0.759 | 0.706 |
       | Real ownership, before | 0.686 | 0.725 | 0.661 | 0.680 | 0.697 | 0.693 |
       | Real ownership, now | 0.658 | 0.705 | 0.667 | 0.659 | 0.657 | 0.656 |

       Every stacking and pairing feature now reads within 0.015 of 0.5. Before, bring-backs
       read 0.47, a running back with his pass catchers 0.48 and 0.47, and a second game's two
       sides 0.55. What gives the fields away is step 4's: the least-owned player (0.44 from
       the projected ownership), the projected ownership in all (0.46) and the salary left
       (0.47).
       Single entries are told apart as before.
     - Payout lines. On the week's real points the top 1% is 176.6 from the projected
       ownership and 174.6 from the real (before 176.2 and 174.3; real 173.4). The cash line
       is 140.3 and 138.3 (140.5 and 138.2; real 138.6), and the shaken fields' 138.8 to 141.9.
       Over the 10,000 slates every simulated field's lines sit within 0.6 points of the real
       field's, with the gaps' spread and correlation as before.
     - Grading, at three seeds of the shaken versions as in step 2: the same lineups and
       slates, the ROIs and rank correlations the seeds' averages.

       | | Your entries | Real, 1 entry | Real, 2–19 | Real, 20–149 | Real, 150 | All real |
       |-|-------------:|--------------:|-----------:|-------------:|----------:|---------:|
       | ROI (%), real field | −13.8 | −39.8 | −31.6 | −12.3 | +8.3 | −18.9 |
       | ROI (%), weekly grading, before | −15.7 | −38.2 | −29.9 | −7.9 | +8.2 | −17.0 |
       | ROI (%), weekly grading, now | −21.1 | −40.2 | −31.2 | −10.2 | +5.9 | −18.9 |
       | Its sd from seed to seed, before | 4.0 | 3.6 | 1.0 | 2.2 | 4.5 | 2.8 |
       | Its sd from seed to seed, now | 1.3 | 1.9 | 2.1 | 1.3 | 1.7 | 1.1 |
       | Rank correlation, before | 0.83 | 0.93 | 0.89 | 0.84 | 0.83 | 0.888 |
       | Rank correlation, now | 0.81 | 0.93 | 0.89 | 0.84 | 0.82 | 0.887 |

       - Real lineups now grade as the real field grades them on average (−18.9 against
         −18.9). Each kind is closer than before except the 150 entries, and the ROIs swing
         less with the seed. Lineups rank as before (the three seeds' grades averaged: 0.903
         against 0.902).
       - The user's entries grade 5.4 points lower than before, 7.3 below the real field.
         Against the field from the projected ownership alone they grade better than before
         (−16.4 against −17.3, seed 1; from the real ownership, −5.3 against −7.3), so the drop
         comes through the shaken versions. A lineup's game stack is its QB and every player
         of his game it holds. The user's stacks sit in 0.138% of the shaken fields' lineups,
         about as often as in the real field (0.143%); before, 0.112%. So the shaken fields
         had left the user's stacks more room than the real field does. Prizes are divided by
         1.16 on average (1.12 to 1.22; before 1.14). The user's lineups that lost most are
         the single stacks (10.7 points; double stacks 3.7) and those with Cousins, Penix,
         Purdy and Goff.
   - **The change.**
     - `ffsim/field.py`: the opponent field (the `stacking` path of `LineupSampler`) is drawn a
       position at a time. First the quarterback, the entrant's favourite among his pass
       catchers and the defense. Then the receivers, the tight end and the running backs (the
       tight end first when he's the favourite), and the flex last. Each player keeps one
       random draw per lineup. After each pick, the players left lean toward or away from it
       by team and position, with these weights (`PAIRING`; 1 is no lean):
       - the QB's own pass catchers: the favourite (`first_teammate`), the others
         (`more_teammates`), and any once two are in (`third_teammate`);
       - the opposing pass catchers once one of his own is in (`opponent`), and once one of
         theirs is too (`opponent_more`);
       - the defense facing the QB (`dst_vs_qb`) or with him (`dst_with_qb`), players facing
         the defense (`player_facing_dst`), running backs and pass catchers with their own
         defense (`rb_with_own_dst`, `catcher_with_own_dst`), running backs with the QB and
         with his opponent (`rb_with_qb`, `rb_facing_qb`), and a running back with his own
         pass catchers (`rb_with_own_catcher`);
       - away from the QB's game: two pass catchers of one team (`catchers_one_team`), pass
         catchers facing each other (`catchers_facing`), a running back and an opposing pass
         catcher (`rb_facing_catcher`), and two running backs facing each other
         (`rbs_facing`).

       With every weight at 1 it draws the old builder's lineups, draw for draw (5,000
       checked). The candidates and `ffsim ask` keep their own path.
     - `ffsim/settings.py`: each kind of entrant has its own 5 stacking and 12 pairing weights
       (`_STACKING`, `_PAIRING`); without groups, the 150-entry players' are used. The fit:
       the field from 6 December's real ownership, 100,000 lineups a round, and each kind's 17
       statistics against the real ones. Each weight moves by its statistic's ratio, real over
       simulated (in odds for the stack shapes), to the power 0.8 and within half and double.
       Ten rounds, each a calibrated build started from the last one's player weights. The
       weights are the average (in logs) of rounds 4 to 9 and the last update. Round 0's
       largest miss by kind was 0.61 to 1.07 (in logs); from round 5 most were within 5%.
     - `ffsim/fieldcheck.py`: `pair_types` types every pair of the slate's players,
       `pair_lifts` gives a field's lift by type, and `pair_report` the rest above (the kinds,
       the pairs one by one, the QBs, the games); `check_week` runs it. `lineup_table` adds the
       defense with its QB, a running back with his own pass catchers, the most from a game
       other than the QB's and both sides of such a game. The construction tables and the
       classifier read them.
     - `ffsim field-check` prints the pair tables after the construction ones and saves them
       (`pairs_*.csv`).
   - **Speed and tests.**
     - Drawing 20,000 lineups takes 0.55 seconds (0.60 before), and a field builds faster:
       6 December's in 165 and 157 seconds (194 and 182), 13 December's in 159 (188). The pair
       report takes 3 seconds. `field-check` on 6 December took 15 minutes, with other runs
       alongside.
     - `tests/test_fieldcheck.py`, 2 new tests (11 in all):
       - the lifts against a count made lineup by lineup, the "another game" ones too;
       - two fields of one builder, one taken as a made-up contest's real field, alike in the
         pair report: each type within 10% (150 entries within 20%), pair by pair correlated
         above 0.7, the QBs' and the games' shares within 3 points.

       The test of a field the builder drew itself now checks the pair report too.
     - `tests/test_ffsim.py`, 1 new test: each new weight moves the field its way. That's a
       third pass catcher, a second bring-back, the bring-back with a stack and not without
       one, a running back with his own pass catcher, the defense with its QB and a second
       game.
     - The full suite passes (274 tests).
   - **What's left.**
     - One week's weights, fitted to the real ownership. On 13 December's early games the
       misses halved, but a player facing the defense went from about right to a third too
       common, and the 150-entry players' stacks are still too deep. Now refitted on the
       final 6 and 13 December standings together, with step 4's kinds (step 4, the stacks on
       another week). Refit on every week added.
     - Each QB's shapes. The field's shapes are right, each QB's no better than before (6.5
       points on two pass catchers). What makes the field double up one QB more than his
       teammates' ownership gives isn't in the builder.
     - A QB without a pass catcher of his own goes with an opposing one in 21.6% of real
       lineups and 17.7% of simulated ones: the bring-back now leans in only with a stack.
       It's 0.5% of lineups.
     - Pair by pair: chalk running backs together, and a few QBs' stacks. Step 4 (how far
       entrants spread from the ownership).
     - The user's entries grade 7.3 points below the real field, while real lineups grade as
       the real field grades them. More weeks, with the user's entries in each, will say
       whether the weekly grading undervalues lineups like the user's.
     - The top end. On 6 December the simulated fields' lines sit on the real field's over
       the slates, and their top 1% runs 1 to 4 points high on the week's real points, as
       before. The README's known gap (15 November, when one game turned into a shootout and
       the real top 1% was 4 points higher) needs those standings.
4. **How well entrants build.** Done. Each kind of entrant now leans from the field's ownership
   as its real counterpart does: toward or away from value and the popular players, along a
   taste of its own that each field draws afresh, and with some of its entrants chasing value
   harder than others. Casual entrants build about a quarter of their lineups as 150-entry
   players do, and every kind builds 0.2% of its lineups as an optimizer would. Fitted on 6
   December, the field now has the real field's spread of lineup projections and its share of
   lineups at every distance from the best one, and it shares lineups near the best about as
   often. On 13 December's early games, which the fit didn't see, the kinds' leans miss by a
   third of what they did. Each kind's stacking and pairing weights (step 3) were refitted with
   the leans in place.

   `ffsim field-check` now measures how well lineups are built (`build_report`). The best
   lineup is the highest-projected one the contest's rules allow (`best_lineup`, on ETR's
   projections), and a lineup's gap is how many points it projects below it. The report gives:
   - each kind's lineup projections by percentile, its shares within 4, 6, 10 and 15 points of
     the best, and its lineups holding a player projected under 0.5% owned or leaving $1,000 or
     more unspent;
   - lineups by gap, in bands, with the share of each band's lineups another entrant holds too;
   - each kind's leans (`kind_leans`): over the players at 0.5% or more, the log of the kind's
     ownership over the whole field's, regressed on the player's log ownership and on his value
     gap (projected points per $1,000 less his position's ownership-weighted average), and the
     sd of what's left;
   - duplicates: lineups another entrant holds too, those held 5 or more times, and those one
     entrant entered more than once;
   - the weakest lineups: those holding a player the projections leave out, with their real
     points.

   Figures are 6 December's unless said: the real field against the fields built from the
   projected ownership (the weekly run's main field) and from the real ownership. "Before" is
   step 3's builder, "now" this step's.

   - **Results.**
     - The best lineup projects 148.6 points: Rattler, Bijan Robinson, Gibbs, London, Evans,
       Otton, Singletary, Malachi Fields and the Broncos. 13 entrants held it. Lineups by gap,
       as a percent of lineups / the percent of those another entrant holds too:

       | Points below the best | Real | Real ownership, before | Projected, now | Real ownership, now |
       |-----------------------|-----:|-----------------------:|---------------:|--------------------:|
       | 0–2 | 0.08 / 85 | 0 / – | 0.11 / 92 | 0.09 / 85 |
       | 2–4 | 0.40 / 62 | 0.06 / 10 | 0.41 / 56 | 0.43 / 54 |
       | 4–6 | 1.40 / 43 | 0.78 / 25 | 1.35 / 36 | 1.29 / 33 |
       | 6–8 | 3.60 / 26 | 4.60 / 26 | 3.60 / 25 | 3.54 / 24 |
       | 8–10 | 6.93 / 14.7 | 8.62 / 15 | 6.67 / 12.7 | 6.57 / 12.5 |
       | 10–12 | 9.99 / 6.2 | 6.41 / 3.6 | 9.91 / 5.2 | 9.52 / 4.4 |
       | 12–15 | 17.95 / 2.3 | 12.80 / 0.6 | 18.33 / 1.7 | 17.25 / 1.2 |
       | 15–20 | 26.90 / 0.67 | 30.75 / 0.19 | 29.46 / 0.39 | 27.48 / 0.21 |
       | 20 or more | 32.76 / 0.36 | 35.98 / 0.01 | 30.17 / 0.017 | 33.81 / 0.025 |

       Before, the field had almost nothing within 4 points of the best (0.06% of lineups
       against 0.48%) and too much 15 or more below (67% against 60%). Now each band holds
       about the real share, from either ownership. Within 4 points every kind is close (real
       0.45, 0.42, 0.48 and 0.53% from single to 150 entries; from the real ownership 0.51,
       0.43, 0.44 and 0.66%). Lineups near the best are shared about as often as real ones;
       those 10 or more points below, less (below).
     - Each kind's leans, real / projected / real ownership:

       | Kind | On log ownership | On points per $1,000 | Left over (sd) |
       |------|------------------|----------------------|----------------|
       | Single entry | 0.17 / 0.13 / 0.22 | −1.10 / −0.75 / −0.99 | 0.42 / 0.36 / 0.36 |
       | 2–19 entries | 0.13 / 0.09 / 0.14 | −0.84 / −0.58 / −0.75 | 0.25 / 0.20 / 0.21 |
       | 20–149 entries | −0.06 / −0.04 / −0.05 | 0.26 / 0.09 / 0.15 | 0.14 / 0.16 / 0.17 |
       | 150 entries | −0.19 / −0.15 / −0.23 | 1.19 / 0.90 / 1.08 | 0.29 / 0.28 / 0.28 |

       Casual entrants lean toward the popular players and away from value; 150-entry players
       the other way, and every kind's lineups differ from the field's ownership by more than
       the two leans explain. The November kinds had it the other way round on ownership:
       single entries were the loosest builders (sharpness 0.65), and no kind leaned on value.
       From the projected ownership the leans come out a quarter to a third weaker than the
       real ones; the fit was made from the real ownership.
     - 13 December's early games, which the fit didn't see (the 108 players there at 0.5% or
       more; the fields from the real ownership of the early games' players and ETR's for the
       rest), real / before / now:

       | Kind | On log ownership | On points per $1,000 | Left over (sd) |
       |------|------------------|----------------------|----------------|
       | Single entry | 0.29 / −0.21 / 0.14 | −1.32 / 0.03 / −0.87 | 0.38 / 0.06 / 0.34 |
       | 2–19 entries | 0.20 / −0.11 / 0.11 | −0.90 / 0.04 / −0.63 | 0.21 / 0.04 / 0.19 |
       | 20–149 entries | −0.11 / 0.07 / −0.06 | 0.43 / −0.01 / 0.14 | 0.15 / 0.05 / 0.13 |
       | 150 entries | −0.37 / 0.15 / −0.17 | 1.53 / −0.07 / 0.90 | 0.32 / 0.04 / 0.26 |

       The average miss on log ownership is 0.12 now against 0.37 before, on value 0.41
       against 1.08, and on what's left 0.03 against 0.22. Every kind leans the right way now,
       by half to two-thirds as much as the real ones did (20–149 entrants on value, a third);
       real entrants leaned harder that week than on 6 December.
     - The spread. Lineup projections spread with an sd of 7.10 points in the real field, 6.29
       from the projected ownership and 6.83 from the real (before 5.91 and 6.30); lineup
       ownership (the sum of the players' log projected ownership) 3.75, 3.20 and 3.76 (before
       2.97 and 3.39). By kind, without the lineups holding a player the projections leave out:
       real 7.20, 7.25, 6.65 and 5.68 from single to 150 entries, from the real ownership
       6.4–6.8, 6.8–7.0, 6.7–6.8 and 5.8–5.9 over three seeds. The bottom 1% of lineups
       projects 111.5 real, 114.7 and 112.6 now (117.0 and 115.4 before).
     - Within a kind, about half the spread lies between entrants. The sd of entrants' average
       projections (each entrant weighted by its lineups) against the sd within an entrant's
       lineups: 5.5 and 5.4 for 2–19 entrants, 4.7 and 4.7 for 20–149, 3.8 and 4.3 for 150.
       150-entry players' averages run from 126.7 to 139.1 between their 5th and 95th
       percentiles. The builder draws each lineup's value lean afresh, so its entrants don't
       differ: step 5.
     - The weakest lineups. 0.80% of real lineups hold a player the projections leave out:
       1.92% of single entries', 1.29% of 2–19 entrants', 0.88% and 0.09% of the bigger
       kinds'. 73 of the 76 such players scored nothing, and those lineups scored 110.3 points
       on average against 121.5 for the rest. Andy Dalton, unprojected, scored 12.4 points for
       Atlanta in 361 lineups, while Michael Penix Jr., projected for 16.0 points and 10%
       ownership, scored nothing and was still in 6.6% of lineups (7,815): swaps not made.
       Simulated lineups never hold an unprojected player.
     - Duplicates. Percent of lineups another entrant holds too:

       | | All | Single entry | 2–19 | 20–149 | 150 |
       |-|----:|-------------:|-----:|-------:|----:|
       | Real | 4.22 | 2.32 | 3.03 | 4.59 | 5.39 |
       | Projected ownership, now | 3.49 | 1.00 | 1.64 | 3.40 | 5.75 |
       | Real ownership, now | 3.12 | 1.02 | 1.39 | 3.21 | 5.05 |

       In a group of 5 or more: 0.69% real, 0.42% and 0.39% now (before 0.25% either way).
       Lineups sharing with any other entry, one's own included: 5.80% real, 3.49% and 3.12%
       now (2.88% and 3.02% before). 1.68% of real lineups are ones their entrant entered more
       than once (3.0% of 2–19 entrants' lineups, 2.7% of 20–149's, 0.7% of 150's): step 5.
       - Where real duplicates sit. Shared lineups leave less salary unspent ($31–54 on
         average by kind, against $107–113) and hold more popular players. A band of the gap
         from the best is shared about equally by every kind (6–8 points: 26.7% of single
         entries' lineups there, 25.7% of 150 entrants'): casual entrants share less because
         fewer of their lineups are near the best. About half of casual entrants' shared
         lineups are held only by other casual entrants.
       - Copies far from the best. 700 distinct shared lineups lie 10 or more points below
         the best, most held by two entrants. One 20.3 points below with $300 unspent was held
         by 25 entrants of every kind, one 19.1 below by 17 casual entrants, one 10.1 below
         (with Penix) by 17. A builder that draws each lineup on its own doesn't make these.
       - From field to field. A simulated field's sharing moves with its taste: from the real
         ownership, 3.1–3.7% of lineups over three seeds (in a group of 5 or more 0.39–0.53%).
         The fit used one seed throughout, whose taste gave the most of five tried (3.89%,
         against 2.95–3.49% at the others, before the stacking refit). 6 December's own salary
         target and kinds' shares, in place of the averages, moved it by 0.1–0.2 points either
         way.
     - How lineups are built. With the leans in place and step 3's stacking, more quarterbacks
       went without a pass catcher: 15.1% from the real ownership against 12.7% real, and
       150-entry players 9.1% against 6.1%. Leaning on value draws cheap players from other
       teams. So each kind's stacking and pairing were refitted (below):

       | A lineup | Real | Projected, before | Now | Real ownership, before | Now |
       |----------|-----:|------------------:|----:|-----------------------:|----:|
       | QB with no pass catcher | 12.7 | 14.3 | 14.4 | 13.0 | 13.2 |
       | QB with 2 pass catchers | 36.0 | 35.9 | 35.3 | 35.7 | 35.1 |
       | QB with 3 or more | 2.8 | 3.6 | 4.0 | 2.8 | 2.9 |
       | Stacks with a bring-back (% of stacks) | 36.4 | 38.3 | 37.3 | 36.9 | 36.0 |
       | 4 or more from one team | 7.2 | 9.2 | 9.1 | 8.2 | 8.2 |
       | 5 or more from one game | 9.0 | 9.8 | 9.3 | 8.8 | 8.5 |
       | Both sides of a game other than the QB's | 50.5 | 49.3 | 50.0 | 50.5 | 50.8 |
       | Salary left: none | 51.3 | 47.3 | 48.7 | 47.0 | 48.7 |

       By kind, QB with no pass catcher, real / real ownership now: 29.8 / 31.1, 17.9 / 18.4,
       9.2 / 8.5 and 6.1 / 6.1. The pair lifts from the real ownership are within 7% of the
       real ones but for two rare types (the QB facing the defense, 0.14 against 0.12, and two
       running backs of one team, 0.90 against 0.76; 0.004 and 0.003 pairs a lineup). Lineups
       leave $128 unspent on average (before $139; real $111). The target is three contests'
       average (49.0% use the whole cap and 5.6% leave $500 or more; on 6 December 51.3% and
       4.7%), and the simulated lineups that leave some leave more.
     - 13 December's early games again, stacks and pairs: step 3's 17 statistics, the fields
       from ETR's projected ownership, 80,000 lineups at three seeds each. The average miss,
       |log(simulated / real)|, is 0.167 now, 0.180 with this step's leans and step 3's
       weights, and 0.128 for step 3's builder. By kind now 0.132, 0.119, 0.159 and 0.261
       (step 3 0.101, 0.108, 0.117, 0.205). The leans cost three pass catchers (10.5% of stacks
       of two or more against 7.0% real, 9.0% with step 3's builder), the defense with its own
       players (QB + own defense: lift 0.85 against 1.25, 0.95 before) and a second game's
       pairs (pass catchers facing each other there 0.45 against 0.37, 0.37 before). Mixing
       kinds that favour different players moves pairs, by how much depends on the slate.
     - The classifier (AUC):

       | The simulated field | Shape | Named | 1 entry | 2–19 | 20–149 | 150 |
       |---------------------|------:|------:|--------:|-----:|-------:|----:|
       | Projected ownership, before | 0.780 | 0.802 | 0.874 | 0.852 | 0.759 | 0.706 |
       | Projected ownership, now | 0.787 | 0.818 | 0.875 | 0.852 | 0.764 | 0.728 |
       | Real ownership, before | 0.658 | 0.705 | 0.667 | 0.659 | 0.657 | 0.656 |
       | Real ownership, now | 0.657 | 0.717 | 0.640 | 0.652 | 0.655 | 0.667 |

       From the real ownership the features this step aimed at read close to 0.5 now: the
       projection 0.509 (before 0.523), the projected ownership in all 0.505 (0.518), the
       least-owned player 0.509 (0.528) and the salary left 0.482 (0.468); every other shape
       feature is within 0.01. From the projected ownership the ownership gives the field away
       a little more than before (the least-owned player 0.42 against 0.44, the projected
       ownership in all 0.44 against 0.46): real lineups hold a player ETR put under 0.5% in
       15.1% of lineups, that field in 8.5%, which is ETR's misses (step 2). With the players
       named, the real-ownership field reads a little more simulated than before (0.717
       against 0.705): each field's taste is its own.
     - Payout lines. On the week's real points the top 1% is 177.0 from the projected
       ownership and 174.3 from the real (before 176.6 and 174.6; real 173.4), the cash line
       141.6 and 138.4 (140.3 and 138.3; real 138.6). Over the 10,000 slates the simulated
       fields' lines sit within 0.6 points of the real field's: from the projected ownership
       0.4 to 0.5 points high, from the real 0.1 to 0.3 low.
     - Grading, at three seeds of the shaken versions as in steps 2 and 3: the same lineups and
       slates, the ROIs and rank correlations the seeds' averages.

       | | Your entries | Real, 1 entry | Real, 2–19 | Real, 20–149 | Real, 150 | All real |
       |-|-------------:|--------------:|-----------:|-------------:|----------:|---------:|
       | ROI (%), real field | −13.8 | −39.8 | −31.6 | −12.3 | +8.3 | −18.9 |
       | ROI (%), weekly grading, before | −21.1 | −40.2 | −31.2 | −10.2 | +5.9 | −18.9 |
       | ROI (%), weekly grading, now | −15.9 | −39.7 | −27.9 | −6.3 | +4.5 | −17.3 |
       | Its sd from seed to seed, before | 1.3 | 1.9 | 2.1 | 1.3 | 1.7 | 1.1 |
       | Its sd from seed to seed, now | 2.2 | 1.3 | 0.3 | 1.4 | 5.4 | 1.4 |
       | Rank correlation, before | 0.81 | 0.93 | 0.89 | 0.84 | 0.82 | 0.887 |
       | Rank correlation, now | 0.85 | 0.94 | 0.89 | 0.82 | 0.82 | 0.883 |

       - The user's entries grade 2.1 points below the real field, against 7.3 before, and
         rank better (0.85 against 0.81).
       - Real lineups grade 1.6 points high on average. 2–19 and 20–149 entrants' lineups
         grade 4 and 6 points higher than the real field grades them: they're copied in the
         real field and rarely in the simulated one, so their prizes are split less. The 500
         sampled 20–149 lineups average 0.57 real copies; in the simulated fields they meet
         0.04 opponents with the same lineup on a slate, against 0.59 in the real one.
         150-entry players' grade swings most with the seed (sd 5.4).
       - Lineups rank as before (the three seeds' grades averaged: 0.899 against 0.903).
   - **The change.**
     - `ffsim/field.py`: each group of the field leans from the field's ownership by
       `value_lean` times each player's value gap (`value_gap`) and by `random_lean` times a
       taste: one standard normal draw per player, drawn afresh for each field and shared by
       every group. With `value_spread`, each lineup's value lean is the group's plus
       `value_spread` times a draw of its own (`_each_lineup`, through `salary_tilt`, `sample`,
       `_draw` and `_draw_built`). Without leans the field is drawn as before, draw for draw.
     - `ffsim/settings.py`: ten groups, `_group` taking the leans. Each kind of entrant's own
       lineups; for single and 2–19 entrants a "sharp" share built with the 150-entry players'
       leans and the kind's own stacking and pairing (23% and 28% of the kind); and for every
       kind 0.2% optimizer-style lineups, each the highest-projected of 20 draws with a value
       lean of 5.78 (before, 9–18% of each kind, the best of 40 draws). The kinds' shares are
       the average of the 8 and 15 November and 6 and 13 December Flea Flickers, and the salary
       left the average of 8 November, 6 December and 13 December's early games. The stacking
       and pairing weights (`_STACKING`, `_PAIRING`) are refitted.
     - The fit. Each round builds a calibrated field of the real field's size from 6
       December's real ownership and moves each parameter toward its real figure: a kind's
       sharpness by its lean on log ownership, its value lean by its lean on value, its taste
       by what's left (less the sampling noise), its value spread by its sd of lineup
       projections, the casual kinds' sharp share by their share of lineups 6 to 10 points
       below the best, the optimizer share by the field's share within 4 points, and the
       optimizer's value lean by how often those lineups are held by another entrant. The
       calibration to the ownership undoes a change every kind makes alike, so the kinds'
       average sharpness and value lean (by share) are held at 0.975 and 0.415. The first fit
       (each kind its own optimizer share, the best of 10, no spread) matched the leans but not
       the spread (sd 6.0 against 6.9) or the duplicates (2.3% against 4.3%). The second added
       the spread and one optimizer style for every kind; its averages wandered with the
       noise, and single entries' lineups 6 to 10 points below the best stayed too few: real
       single entries are a mass of weak lineups and a quarter built like 150-entry players'.
       The third, kept, added the casual kinds' sharp share and held the averages, with one
       seed throughout: 14 rounds of 117,756 lineups, the parameters the average of rounds 7
       to 13 and the last update. The optimizer's value lean reached the fit's ceiling, 6, in
       the last two rounds.
     - Then step 3's fit of the stacking and pairing, with the leans in place: 8 rounds of
       100,000 lineups from step 3's weights, a new seed each round, the weights the average
       (in logs) of rounds 3 to 7 and the last update. The 150-entry players' favourite pass
       catcher went from 65.7 to 106; the other weights moved by a fifth or less. Each round's
       taste moves the statistics, so the kinds' misses stayed at 2–8% on average (step 3's
       fit, without taste, reached 1–3%).
     - `ffsim/fieldcheck.py`: `best_lineup`, `kind_leans` and `build_report`; `check_week`
       returns the report as "builds".
     - `ffsim field-check` prints the build tables after the pair tables and saves them
       (`builds_*.csv`).
   - **Speed and tests.**
     - A field builds faster: 6 December's from the projected ownership in 137 seconds against
       150, side by side. The optimizer-style lineups now draw 20 for each one kept over 0.2%
       of the field, against 40 over 14%. `field-check` on 6 December took 21 minutes with
       other runs alongside.
     - `tests/test_ffsim.py`, 1 new test: a value lean moves a group's ownership toward value
       and its lineups' projections up (about 4.7 points at ±1.5); a taste moves its ownership
       by an sd of about 0.5 at ±0.6, apart from value, and two fields draw different tastes;
       a value spread of 2.0 widens its lineups' projections by about a fifth; and without
       leans the field is drawn as before. The test of the groups' quality reads the new
       groups: optimizer-style lineups project 5 points or more above the rest and spread
       less, and single entries project below their sharp share and below 150-entry players.
     - `tests/test_fieldcheck.py`, 1 new test (12 in all): the build report of a made-up
       contest against a field drawn alike, one wide receiver left out of the projections. It
       checks the best lineup, the bands, the leans, the duplicates and the weakest lineups.
       The test of two fields of one builder now draws both without the taste: a field's own
       taste moves pairs, stacks and games between fields by more than the draw's noise. Over
       six seed pairs of 6,000 lineups, the furthest pair type sat 0.09–0.23 (in logs) apart
       with the taste and 0.03–0.08 without, against the test's 0.1.
     - The full suite passes (276 tests).
   - **What's left.**
     - Casual entrants' duplicates. Single and 2–19 entrants' lineups are held by another
       entrant half as often as real ones, 20–149 entrants' three-quarters as often, and so
       their lineups grade 4–6 points high. Giving the casual kinds' sharp share the 150-entry
       players' stacking raised single entries' sharing (1.13% to 1.44%) but took their stacks
       off (no pass catcher 31.6% to 27.0%, real 29.8%). Entrants' own styles are step 5's.
       The copies far from the best (one lineup 20 points below it held by 25 entrants) aren't
       in a builder that draws each lineup on its own. On 13 December's final standings it went
       the other way for the big players. The field from ETR's ownership copied 150-entry
       players' lineups too often (17% held by another entrant, against 9% real and 14% from
       the real ownership), and it put 41% of lineups within 15 points of the best (real 30%,
       32% from the real ownership). ETR's ownership was chalkier than the real one that week
       (step 2).
     - Entrants. About half of a kind's spread lies between its entrants; the builder draws
       each lineup's value lean afresh. Step 5.
     - Players ruled out and swaps not made: 0.8% of real lineups, 1.9% of single entries'.
       The simulated field never holds them.
     - The stacks on another week. On 13 December's early games the 17 stacking and pairing
       statistics miss by 0.167 against step 3's 0.128: three pass catchers, the defense with
       its own players and a second game's pairs. Both fits were one week's. With the final 13
       December standings, both are now refitted on the two weeks together. Each round built
       both weeks' fields, each from its real ownership with its own kinds' shares and salary
       left, and moved each setting by the two weeks' average miss. The kinds took 14 rounds,
       then their stacking and pairing 8, as before (16 and 10 minutes). 13 December's own fit
       was made the same way, to check each week's fit on the other week; 6 December's is the
       one that was in place. Simulated less real over three seeds, with fields from the real
       ownership, on 6 / 13 December:

       | Miss | 6 December's fit | 13 December's fit | Both weeks' fit |
       |---|---|---|---|
       | 17 stacking and pairing statistics (average \|log\|) | 0.034 / 0.137 | 0.154 / 0.053 | 0.078 / 0.083 |
       | The kinds' lean on log ownership (average \|miss\|) | 0.028 / 0.081 | 0.153 / 0.053 | 0.080 / 0.036 |
       | The kinds' lean on value | 0.069 / 0.335 | 0.378 / 0.084 | 0.192 / 0.126 |
       | The kinds' sd of lineup projections (points) | 0.18 / 0.91 | 0.45 / 0.14 | 0.27 / 0.32 |
       | Casual lineups 6–10 points below the best (% points) | 0.34 / 0.89 | 1.05 / 0.11 | 0.86 / 0.31 |
       | Lineups within 4 points of the best (% points) | +0.01 / +0.18 | −0.27 / −0.25 | −0.13 / −0.09 |
       | Lineups shared with another entry (% points) | −0.6 / +2.0 | −1.4 / +0.2 | −1.1 / +0.9 |

       Each week's own fit misses the other week by about twice what the fit on both misses
       either week. On every line, the fit on both misses each week by less than the other
       week's own fit does, so it's kept. The seeds move the stacking miss by about 0.01. This
       is a check, not a test: the fit on both saw each week. A third week will say how far it
       misses a week it didn't see. Real entrants leaned harder on 13 December and spread
       their lineups wider (sd 9.2 points against 7.1), so the fit on both leans harder than 6
       December's entrants did and less than 13 December's.

       The settings moved toward 13 December's:
       - Single and 2–19 entrants are sharper (1.49 and 1.35, from 1.36 and 1.26) and lean
         harder away from value (−2.08 and −1.54, from −1.80 and −1.38). A fifth and a quarter
         of their lineups are built as 150-entry players build theirs (from 23% and 28%).
       - 150-entry players are flatter (0.61, from 0.72) and lean harder toward value (2.36,
         from 2.05).
       - The value spreads sit closer together (0.96–1.52, from 0.58–1.93).
       - The optimizer's value lean is at the ceiling, 6, and its share is 0.20% (from 0.24%).
       - In the stacking, the 150-entry players' favourite pass catcher went from 106 to 119
         and their third from 3.5 to 2.6. Single entries' bring-back went from 1.9 to 2.5.
       - The salary left is now the average of 8 November and the final 6 and 13 December
         standings. 13 December's real lineups left $128 unspent on average, 6 December's $111.

       `ffsim field-check` on both weeks, before and after (one seed each), on 6 / 13
       December:

       | Measure | Before | After |
       |---|---|---|
       | Stacking and pairing by kind from the real ownership (5 shapes, 12 pair lifts; average \|log\|) | 0.031 / 0.161 | 0.082 / 0.081 |
       | The same from ETR's ownership | 0.068 / 0.158 | 0.100 / 0.092 |
       | The kinds' lean on value from ETR's ownership (average \|miss\|) | 0.26 / 0.40 | 0.07 / 0.32 |
       | Lineups another entry holds too, from ETR's (real 5.8 / 9.4%) | 3.5 / 11.9% | 3.1 / 10.5% |
       | In a group of 5 or more, from ETR's (real 1.1 / 2.2%) | 0.4 / 4.8% | 0.3 / 3.7% |
       | Classifier AUC on shape, from ETR's | 0.787 / 0.816 | 0.781 / 0.807 |
       | Real lineups ranked by the weekly grading against the real field (rank correlation) | 0.887 / 0.883 | 0.875 / 0.898 |
       | The user's entries, the same | 0.846 / 0.784 | 0.836 / 0.869 |
       | Real lineups' ROI, weekly grading less the real field, by kind (average, either way) | 5.2 / 9.6 | 2.1 / 6.0 |
       | The user's entries' ROI, the same | −0.4 / −16.5 | −6.0 / −14.3 |
       | Cash line over 10,000 slates from ETR's, less the real field's | +0.51 / +2.73 | +0.50 / +2.60 |

       Over both weeks, the refit misses less on the stacking and pairing, the kinds' leans
       from ETR's ownership (the weekly run's), the duplicates and how far lineups can be told
       from real ones. It grades each kind's real lineups closer to the real field, by 3–4
       points, and ranks them about as well (0.887 on average, against 0.885). The user's
       entries rank better on 13 December and a little worse on 6 December. They grade 6.0 and
       14.3 points below the real field (0.4 and 16.5 before), and from seed to seed such
       grades move by 0.3–5 points (the results above). Refit on every week added: November's
       standings and the weeks after.

       One test failed with the refit: `test_heavily_shared_lineups_can_be_left_out` needs its
       picks without the cap to include a lineup the field holds too. On its top-heavy contest
       the split puts the picker off such lineups, so whether one got in came down to the
       seed: 2 of 5 seeds with the old field, 1 of 5 with the refit. The test now plays a
       double-up, which pays every place alike, so sharing costs nothing. Its uncapped picks
       held 1–3 shared lineups (78–109 expected copies) on all 8 runs tried, with either
       field. The full suite passes (299 tests).
     - The taste is drawn for each field, so one field's duplicates and stacks are one draw:
       its sharing ran 3.1–3.7% over three seeds. The weekly run grades against four shaken
       fields, each with its own.
     - Salary: the simulated field leaves $126–131 unspent on average, against $111 real on 6
       December and $128 on 13 December.
     - The optimizer's value lean sits at the fit's ceiling, 6, on the two weeks together
       (5.78 on 6 December alone, 5.43 on 13 December alone).
5. **Entrants, not entries.** Done. Real entrants tie their lineups together. They enter some
   lineups more than once, build around fewer quarterbacks and reuse cores of two and three
   players. Two of a 150-entry player's lineups share 1.84 players, against 1.37 for the same
   lineups dealt at random. The builder draws each lineup alone, so its entrants don't tie
   theirs. A prototype drew each entrant's lineups together and reproduced most of the ties.
   Once each lineup was drawn the same way, the ties moved the payout lines by 0.2 points at
   most: the winning score down 0.12, the cash line up 0.2. They moved the grades and their
   order no more than one field differs from the next. So the builder still draws each lineup
   alone. `ffsim field-check` now measures each entrant's lineups as a set (`entrant_report`).
   It also counts the copies of a graded real lineup that its own entrant entered.

   The set measure (`entrant_sets`) covers each kind of entrant that enters more than once:
   - the lineups an entrant had entered already;
   - its players per lineup and its quarterbacks;
   - its most-used player's, quarterback's, pair's and trio's shares of its lineups (the trio
     is the core its lineups share most);
   - over every two of its lineups: the players they share, how often 5 or 7 or more, and how
     often the quarterback.

   It's measured three ways:
   - on the real field;
   - on the same lineups dealt at random among each kind's entrants, at their real sizes
     (`deal_entrants`). That is how lineups drawn one by one fall;
   - on each simulated field, dealt alike.

   - **Results.**
     - 6 December, the real field / its lineups dealt at random:

       | Each entrant's lineups | 2–19 | 20–149 | 150 |
       |------------------------|-----:|-------:|----:|
       | Entrants | 8,101 | 648 | 313 |
       | A lineup it had entered already (% of lineups) | 1.86 / 0 | 1.83 / 0.04 | 0.42 / 0.02 |
       | Players per lineup | 6.68 / 7.66 | 2.18 / 3.09 | 0.66 / 0.90 |
       | Quarterbacks | 3.05 / 3.31 | 9.16 / 13.06 | 12.32 / 17.92 |
       | Most-used player (% of its lineups) | 83.5 / 72.6 | 60.5 / 44.9 | 48.8 / 40.1 |
       | Most-used quarterback (%) | 48.1 / 43.6 | 30.3 / 20.3 | 24.7 / 17.5 |
       | Most-used pair of players (%) | 70.2 / 53.6 | 38.7 / 20.1 | 25.2 / 15.2 |
       | Most-used trio of players (%) | 59.2 / 42.7 | 26.6 / 11.9 | 14.5 / 6.9 |
       | Players two of its lineups share | 2.47 / 1.14 | 2.23 / 1.25 | 1.84 / 1.37 |
       | Two of its lineups sharing 5 or more (%) | 14.5 / 0.43 | 10.3 / 0.54 | 4.56 / 0.78 |
       | Two of its lineups sharing 7 or more (%) | 4.92 / 0 | 1.90 / 0.01 | 0.41 / 0.01 |
       | Two of its lineups with one quarterback (%) | 16.1 / 9.1 | 18.5 / 8.7 | 16.0 / 9.5 |

       The simulated fields, dealt into entrants of the real sizes, read as the real lineups
       dealt at random. Two lineups share 1.09, 1.22 and 1.43 players in the field from the
       projected ownership and 1.14, 1.25 and 1.40 in the one from the real ownership (dealt at
       random 1.14, 1.25 and 1.37). They use 3.4, 12.4–12.7 and 17.3–17.5 quarterbacks.
     - Repeats. 1.86%, 1.83% and 0.42% of each kind's lineups repeat one their entrant had
       already entered. 4.0%, 12.0% and 5.8% of the entrants do it.
     - Near-copies. Two of an entrant's lineups that share 6 to 8 players swap positions about
       in proportion to the roster. They keep the quarterback in 74%, 83% and 90% of pairs
       (2–19, 20–149 and 150).
     - The ties go beyond the quarterback. Two of an entrant's lineups with one quarterback
       share 3.71, 2.93 and 2.55 other players (dealt at random 1.47, 1.68 and 1.83). Two with
       different quarterbacks share 1.91, 1.69 and 1.51 (1.01, 1.10 and 1.22). They reuse
       running backs most (0.75, 0.77 and 0.72 against 0.49, 0.56 and 0.60), then wide
       receivers, the tight end and the defense.
     - Entrants differ. Take the average number of players two of an entrant's lineups share.
       Between the 5th and 95th percentiles it runs from 0.7 to 4.9 for 2–19 entrants with 4 or
       more lineups, 1.1 to 4.3 for 20–149 and 1.2 to 3.0 for 150. Over the same percentiles
       150-entry players use 5 to 19 quarterbacks (median 13). Step 4's spread between entrants
       is part of it.
     - Copies in grading. A graded real lineup's real copies include the ones its own entrant
       entered, which no other lineup meets. They are 0.090 of 2–19 lineups' 0.152 copies, 0.38
       of 20–149 lineups' 0.57 and 0.004 of 150 lineups' 0.076. Single entries' 0.068 are all
       other entrants'. Own copies sit in 3.4% of the graded 2–19 lineups and 2.2% of the
       20–149 ones. Leave those lineups out and the real field grades the rest within a point
       of the whole set: 2–19 −31.2% against −31.6%, 20–149 −11.6% against −12.3%. So own
       copies aren't why those kinds grade 4–6 points high (step 4). Other entrants' copies
       differ more: 0.19 for a 20–149 lineup in the real field, against 0.04 in the simulated
       ones (step 4's casual duplicates).
     - The prototype (written for this step, not kept in ffsim). Each entrant of a multi-entry
       kind draws three things:
       - A taste of its own: a lean on each quarterback, running back and defense, with sd
         0.65, 0.5–0.8 and 0.6–0.9 by kind. A lognormal draw for each entrant (sd 0.6–0.8)
         scales it, so some entrants tie their lineups harder than others. A taste on pass
         catchers too took the quarterbacks' stacks apart: QB with no pass catcher in 23.6% of
         2–19 lineups (real 17.8%) and 15.8% of 20–149 ones (real 9.1%).
       - Most of its kind's value spread (0.85–0.9 of the sd), its lineups drawing the rest
         each.
       - A plan for each lineup after its first: a repeat of one it has (0.3–1.2%), a near-copy
         (10–30% times its strength; a fresh draw leaning 2.5 toward one of its lineups'
         players) or a fresh lineup.

       It is calibrated to the ownership as the builder is, one lineup per entrant, then drawn
       at the real sizes. One draw from the real ownership, against the real sets:

       | | 2–19 | 20–149 | 150 |
       |-|-----:|-------:|----:|
       | Players two of its lineups share | 2.44 (real 2.47) | 1.86 (2.23) | 1.81 (1.84) |
       | Sharing 5 or more (%) | 16.8 (14.5) | 5.9 (10.3) | 3.7 (4.6) |
       | A lineup it had entered already (%) | 1.7 (1.9) | 2.2 (1.8) | 0.9 (0.4) |
       | Most-used trio (%) | 59 (59) | 22 (27) | 15 (14.5) |
       | Quarterbacks | 2.8 (3.05) | 10.0 (9.2) | 14.8 (12.3) |

       It is close for 2–19 and 150; its 20–149 entrants tie theirs less than real ones do.
     - What it changes. The test is 6 December from the real ownership, on the 10,000 slates,
       with one field taste and three draws of each field. Three fields are compared:
       - lineups drawn alone (as the builder does);
       - the prototype's lineups one per entrant (each lineup drawn as there, with no ties);
       - the prototype's lineups drawn together by entrant.

       Payout lines, the gap to the real field's average (sd over the three draws):

       | Line | Drawn alone | One per entrant | Together |
       |------|------------:|----------------:|---------:|
       | First | −0.32 (0.09) | −0.32 (0.04) | −0.44 (0.02) |
       | Top 0.1% | −0.31 (0.01) | −0.41 (0.02) | −0.36 (0.07) |
       | Top 1% | −0.21 (0.01) | −0.31 (0.03) | −0.20 (0.09) |
       | Cash line | −0.10 (0.03) | −0.14 (0.02) | +0.09 (0.11) |

       - With entrants drawn together, the winning score falls 0.12 points: it is the best of
         fewer, tied lineups.
       - The cash line rises 0.2. Drawn together, the lineups lean a little toward popular
         players and value: players above 10% owned appear 1.4% more often, those under 5%
         1–3% less. The lineups project 0.25 points higher on average.
       - Each move is a fraction of how much the line differs from the real field's slate by
         slate (sd 0.6 to 6.9 points).

       Grades, ROI (%) (sd over the three draws):

       | | Real field | Drawn alone | One per entrant | Together |
       |-|-----------:|------------:|----------------:|---------:|
       | Your entries | −13.8 | −7.9 (4.5) | −7.3 (4.8) | −5.5 (0.8) |
       | Real, 1 entry | −39.8 | −37.7 (0.9) | −36.5 (0.7) | −37.3 (2.1) |
       | Real, 2–19 | −31.6 | −28.2 (0.7) | −28.8 (2.0) | −28.8 (1.0) |
       | Real, 20–149 | −12.3 | −5.4 (1.8) | −4.5 (0.3) | −5.8 (0.7) |
       | Real, 150 | +8.3 | +16.6 (2.7) | +13.9 (0.3) | +16.2 (2.0) |
       | All real | −18.9 | −13.7 (0.3) | −14.0 (0.6) | −13.9 (0.4) |

       - Every difference is within the noise from draw to draw.
       - Lineups rank alike too. Between a field drawn alone and one drawn together, the rank
         correlation of lineups' ROI is 0.90 for the user's entries, 0.89–0.97 for the real
         kinds and 0.937 for all real lineups. Between two fields drawn alone it is 0.91,
         0.89–0.97 and 0.939.
       - Against the real field's grades, the fields drawn together rank lineups no better. For
         the user's entries the rank correlation is 0.87, against 0.88 drawn alone.
     - The prototype's first fits were calibrated with their entrants in place, and their
       lineups came out weaker one by one:
       - the 20–149 and 150 entrants' lineups projected 0.4–0.7 points lower, and single
         entries' 0.3–1.2 higher;
       - the ownership missed by twice as much: the sd of the miss over players above 5% was
         0.5–1.0 points, against 0.25. 8,000 calibration lineups hold only 20 150-entry
         players' tastes.

       Those fields put the top lines 0.1–0.25 points lower and graded the real lineups 2–3
       points higher. What moved was the lineups, not the ties. Calibrated with one lineup per
       entrant, the shift went away.
     - The real ownership a week ends with holds its entrants' tastes: a 150-entry player's
       taste moves 150 lineups. The weekly run's shaken ownership was fitted to how far the
       real ownership misses ETR's (step 2), so it holds that swing already. Entrants drawn
       together on top of it would count it twice.
   - **The change.**
     - `ffsim/fieldcheck.py`: `entrant_sets`, `deal_entrants` and `entrant_report`.
       `check_week` returns the report as "entrants". `grade_both` counts the copies of each
       graded real lineup that its own entrant entered (`own_copies`; by set, "real copies, the
       entrant's own").
     - `ffsim field-check` prints the sets after the build tables and saves them
       (`entrants.csv`).
     - The builder still draws each lineup alone (`ffsim/field.py` is unchanged).
   - **Speed and tests.**
     - The set measure takes about 10 seconds for the real field and three others.
       `field-check` on 6 December took 13 minutes.
     - `tests/test_fieldcheck.py` has 3 new tests (15 in all):
       - the sets of a few made-up entrants: lineups entered twice, players per lineup,
         quarterbacks, the most-used player, pair and trio, and the players two lineups share
         and their quarterback;
       - lineups dealt into entrants of given sizes, the last one cut short;
       - the made-up contest's entrants, who hold chunks of a field drawn lineup by lineup:
         their sets read as the same lineups dealt at random. The players two lineups share
         differ by under 0.2; over ten seeds the widest gap was 0.12.

       The end-to-end test checks the own copies and the sets table.
     - The full suite passes (279 tests).
   - **What's left.**
     - Entrants' ties are measured, not drawn. On one week they moved the payout lines by 0.2
       points at most and the grades within the noise; `field-check` reports them for each
       week added.
     - The rest is step 4's:
       - casual entrants' duplicates (other entrants' copies);
       - players ruled out;
       - the stacks on another week;
       - each field's own taste;
       - salary left;
       - the optimizer's value lean.

     With this step phase 6 is done. The field the weekly run grades against has been measured
     against a real Flea Flicker and refitted where it missed:
     - ETR's ownership misses are shaken as far as they really miss (step 2);
     - lineups put players together as real ones do (step 3);
     - each kind of entrant leans, spreads and reaches the best lineup as its real counterpart
       does (step 4);
     - entrants' ties, which the builder leaves out, don't change what lineups win (this step).

     On 6 December the user's entries grade 2.1 points below what the real field gave them,
     and real lineups rank against the simulated field much as against the real one (rank
     correlation 0.88). Each step was fitted on one week. With the final 13 December
     standings, steps 2 to 4 were refitted on both weeks and each week's fit was checked on
     the other (step 2's and step 4's What's left). The ownership shaking stood. The kinds and
     their stacking and pairing moved to the fit on both weeks. November's standings would
     refit them on more weeks.

### Phase 7: use it for the slate (done)

Phases 1 to 6 made the games, the players, the slates and the opponents real. This phase puts
Scrimmage to work on the slate: in `ffsim simulate` and in the weekly run beside the default
and hybrid simulators. It also tests whether Scrimmage picks better lineups, on the measure
that counts: how the real lineups it rates highly finish in real contests. The weekly run's
default changes only if it does.

What's there already:
- Scrimmage plays real slates in the walk-forward test (`ffsim walkforward --projections`;
  phase 4 step 4), but it hasn't graded a lineup. On ETR's weeks 10 to 14 of 2026 its ranges
  score like the other two simulators' in the middle and best at the top: 2.0% of real points
  land above its 99th percentile, against the default's 4.9% and the hybrid's 3.2%.
- The weekly run simulates each slate twice: once to pick the portfolio, then afresh to grade
  it. Each run is 50,000 slates. Scrimmage plays a game in about 3 milliseconds on one core,
  so a 12-game slate's 50,000 take about half an hour, before its share fit.
- The earlier contest replays (README, the hybrid simulator) graded about 20,000 real Flea
  Flicker lineups from each of 8, 15, 22 and 29 November with the default and hybrid
  simulators. They counted how often the fifth each simulator rated best finished in the top
  1%. Those four standings aren't in this container.
- Contest standings here: 6 December, final. 13 December only as downloaded at 1:35 pm ET,
  where 84% of lineups hold a LOCKED player; the final standings are still to come.

Measured with `ffsim replay` (step 1). Each simulator simulates a week's slate from the
projections at lock, seeing only what was known before the week, as in the walk-forward:
quarterback links and team spreads from earlier games, the hybrid's profile from earlier
seasons, Scrimmage from games before the week. It grades a set of lineups as `ffsim grade`
does, against the weekly run's field. Then each lineup's real finish says which simulator
ranked them best:

- in weeks with final standings: a sample of the real lineups, each finishing where it really
  did;
- in every week with ETR's projections and real points (15 November on): lineups drawn from
  the weekly run's field. Each finishes where its real points place it among another such
  field scored on the same points. This is a proxy. The real field is built otherwise (phase
  6), and on 6 December's real points the projected field's top-1% line stood 3.6 points
  above the real field's (177.0 against 173.4).

The measures, by week and over all weeks:

- each simulator's top fifth and top 2% of lineups (the old replays' cut, and one the size of
  a portfolio's picks): how often they finished in the top 1%, and their real ROI;
- the log score of each simulator's chance of a top-1% finish and of cashing, over every
  lineup, against giving every lineup the same chance. It shows how much a simulator's ranking
  knows, from all the lineups and not only its favourites;
- where two simulators disagree: the lineups only one of them rates in its top fifth, their
  ownership and projection, and how they finished.

Lineups in one week win or lose together, so standard errors come from the differences
between weeks. A few weeks settle little; each week played adds one.

The phase has four steps, fixed now. What the measure shows beyond them goes to the known gaps.

1. **Scrimmage in `ffsim simulate`, and the measure.** Done. `ffsim simulate --engine scrimmage`
   plays a projections file's slate and writes `simulation.npz` and `simulation_report.csv` as
   the other engines do, with each game in `simulation_games.csv`. `ffsim replay` grades
   lineups with each simulator and scores the grades on how the lineups really finished. On the
   baseline no simulator's top-1% chances beat a constant chance yet. Scrimmage's and the
   hybrid's beat the default's by about 0.3 (x1000) a week, 1.2 and 1.6 standard errors.

   - **The engine** (`ffsim/scrimmage_engine.py`).
     - The week is the regular-season week whose games hold most of the slate's
       (`slate_week`; between weeks holding as many, the one nearest the slate's kickoff day),
       or `--week SEASON-WEEK`.
     - Players are matched to their NFL player IDs on the week's roster as the walk-forward's
       real slates are (`slate_ids`; `walkforward.real_slate` now uses it too). A player no
       roster has yet plays as one with no games behind them.
     - A player projected at 0 is out: left out of the games (`Season.play(out=...)`) and
       scored 0. A player listed Out or Doubtful whom the slate has still plays, as before.
     - A player the games can't place takes the default simulator's draws, and the run names
       them. On 6 December that was AJ Dillon (projected 1.0, 0% owned): DraftKings still
       listed him with CAR, and the week's roster had him on PHI.
     - The games are played in batches of 2,500 (`scrimmage.slates.BATCH`), each batch with a
       seed of its own, in worker processes started once a run (`play_pool`). Each worker
       holds the season's game model and quality map (24 MB pickled). The share fit's rounds
       play on the workers too. The first batch keeps the run's seed, so a run of one batch on
       one core plays as before: on 13 December (200 plays) its draws were the same.
     - The report adds each player's 99th percentile, Scrimmage's own average before the share
       fit (`scrimmage_start`) and before centring (`scrimmage_own`), and what drew them
       (`drawn_by`).
     - On 13 December (12 games, 336 players) 10,000 slates took 3.6 minutes on four cores:
       1.8 to ready the season, then 0.6 to fit the shares and 1.2 to play. 50,000 would take
       about 9 (step 2). The peak was 2.6 GB over six processes. Each player's simulated mean
       came within 0.09 points of their projection. The home sides' chances of winning came
       within 0.020 of the moneylines' on average (0.048 at most), and each side's points 0.3
       above its implied total.
   - **The measure** (`ffsim/replay.py`).
     - `ffsim replay` replays every played week with a projections file (its last version)
       and keeps each week's lineups and grades (`out/replay/SEASON-WEEK.csv.gz`). A week kept
       isn't replayed again; the summary is taken over all of them.
     - Each simulator sees only what was known before the week, as in the walk-forward:
       - the default and the hybrid: each quarterback's links from starts before the week,
         and team spreads from earlier seasons;
       - the hybrid: its profile fitted on earlier seasons (the saved profile takes in 2026 to
         week 12, so it would see the weeks replayed);
       - Scrimmage: games before the week.
     - Each simulator grades the week's lineups on 20,000 slates of its own as `ffsim grade`
       does (`grade_lineups`): against the weekly run's four shaken fields, prizes calibrated
       to the rake. Every simulator meets the same fields.
     - Real finishes (`finish`):
       - a real lineup finishes in its own place among the contest's entries, ties sharing
         the prizes they cover;
       - a drawn lineup finishes among 118,849 other drawn ones, as the grader places a lineup
         among its sampled field. The drawn lineups and their field are one draw of the weekly
         run's field: fitting a field to its ownership takes about 135 seconds however many
         lineups it then has.
     - The real set leaves out the user's entries and the 0.8% of lineups holding a player the
       projections don't have.
     - The summary (`summary`): each measure by week, set and simulator; their mean over the
       weeks with a standard error from the weeks; each simulator against the default, week by
       week; and where two disagree (`disagreements`).
   - **Results.** Weeks 10 to 14 of 2026 with drawn lineups, and 6 December's real ones; 20,000
     slates and 20,000 lineups of each set a week; the Flea Flicker's prizes.
     - Each simulator (mean ± se over the five drawn weeks):

       | | Drawn: default | Hybrid | Scrimmage | Real, 6 Dec: default | Hybrid | Scrimmage |
       |-|------:|------:|------:|------:|------:|------:|
       | Every lineup: top 1% (%) | 1.00 ± 0.03 | | | 1.13 | | |
       | Top fifth: top 1% (%) | 0.89 ± 0.22 | 1.06 ± 0.21 | 0.89 ± 0.23 | 0.75 | 1.07 | 0.95 |
       | Top 2%: top 1% (%) | 0.70 ± 0.25 | 1.05 ± 0.40 | 0.80 ± 0.34 | 0.50 | 0.50 | 0.75 |
       | Every lineup: ROI (%) | −34.1 ± 8.6 | | | −22.3 | | |
       | Top fifth: ROI (%) | −37.7 ± 12.5 | −33.1 ± 11.9 | −36.8 ± 12.5 | −49.4 | −44.1 | −42.8 |
       | Log score gain, top 1% (x1000) | −0.80 ± 0.55 | −0.48 ± 0.60 | −0.53 ± 0.57 | −2.13 | −1.58 | −1.26 |
       | Predicted top 1% (%) | 1.13 | 1.12 | 1.12 | 1.09 | 1.11 | 1.10 |
       | Log score gain, cash (x1000) | 8.2 ± 13.9 | 7.7 ± 14.2 | 9.0 ± 12.5 | −21.4 | −20.3 | −17.4 |

     - Against the default, week by week:

       | | Hybrid, drawn | Scrimmage, drawn | Hybrid, real | Scrimmage, real |
       |-|------:|------:|------:|------:|
       | Top fifth: top 1% (points of %) | +0.17 ± 0.05 | −0.00 ± 0.09 | +0.32 | +0.20 |
       | Top fifth: ROI (points) | +4.7 ± 2.5 | +1.0 ± 3.4 | +5.3 | +6.7 |
       | Log score gain, top 1% (x1000) | +0.32 ± 0.20 | +0.27 ± 0.23 | +0.55 | +0.87 |
       | Log score gain, cash (x1000) | −0.50 ± 0.83 | +0.86 ± 1.43 | +1.11 | +4.02 |

     - The top-1% log score gain (x1000) by week:

       | | Week 10 | 11 | 12 | 13 | 14 | 13, real |
       |-|------:|------:|------:|------:|------:|------:|
       | Default | +0.76 | −0.50 | −1.07 | −2.63 | −0.58 | −2.13 |
       | Hybrid | +1.31 | −0.03 | −1.55 | −2.04 | −0.12 | −1.58 |
       | Scrimmage | +1.46 | −1.00 | −1.06 | −1.90 | −0.18 | −1.26 |

     - No simulator's chances of a top-1% finish beat giving every lineup the week's real
       rate, which the constant knows beforehand. The chances also run high on drawn lineups
       (1.12% against 1.00%). The shaken fields are easier to beat than the field the lineups
       came from: the prizes' calibration takes that lift out (README, "Reading the ROI
       numbers"), but the finish rates keep it, and it costs every simulator's score about
       alike. On real lineups the chances sit near the real rate (1.09–1.11% against 1.13%).
     - Every simulator's top fifth finished top 1% less often than the real lineups it chose
       from on 6 December (0.75–1.07% against 1.13%), and on drawn lineups about as often
       (0.89–1.06% against 1.00%). The grades follow real points weakly (rank correlation 0.10
       to 0.15), and projection and ownership strongly (0.57 to 0.73 and 0.44 to 0.58).
     - Scrimmage and the hybrid each beat the default's log score in four drawn weeks of five,
       and on 6 December. The hybrid's top fifth finished top 1% more often than the default's
       in four drawn weeks and level in the fifth (+0.17 ± 0.05 points); Scrimmage's didn't
       (−0.00 ± 0.09).
     - The simulators agree on most lineups. The rank correlation of their grades is 0.81 for
       the default and hybrid, 0.73 for the default and Scrimmage, and 0.67 for the hybrid and
       Scrimmage on drawn lineups (0.80, 0.85 and 0.72 on real ones). Where they disagree on 6
       December, lineups only Scrimmage rated in its top fifth finished top 1% 1.33% of the
       time, against 0.74% for those only the default did (1,355 lineups each). They held less
       ownership (124.7% against 136.7%) and a lower projection (134.0 against 136.5). The
       hybrid's split alike (1.42% against 0.58%). On drawn lineups Scrimmage's split with the
       default came out even (0.91% each), and the hybrid's own picks did best (1.30% against
       0.81%).
     - One week of real standings and five drawn ones settle little: the simulators differ by a
       standard error or two. Step 4 takes the verdict on every week on hand by then.
   - **Speed and tests.**
     - The baseline took 61 minutes on four cores: 10 to 12 minutes a week, the first 17 with
       the test suite running beside it. Most of a week goes to fields: the weekly run's five
       (four shaken and the projected one) and the drawn one. Scrimmage's 20,000 slates took 2.4
       to 3 minutes a week (4.2 beside the suite), and readying 2026 for it 1.7 once. Peak
       memory was 5.7 GB.
     - `tests/test_slates.py` has 2 new tests: batches played in worker processes come out as
       the same batches played here (the first as a run of its size, the second not a copy);
       and a player in `out` sits while a listed-injured player on the slate plays.
     - `tests/test_replay.py` (new, 8 tests):
       - a week as SEASON-WEEK; a slate's week from a made-up schedule (the most games, then
         the nearest day, a playoff game not counted); the kickoff day;
       - the engine's bookkeeping around a stand-in season: a new player's ID, a player
         projected at 0 out (even one the games can't place), and the default's draws
         for a team not in the games;
       - finishes in a whole contest (the prizes add up to the pool, three tied for first
         sharing theirs) and among a drawn field (as `Contest.expected_payout`);
       - the log score;
       - the summary on two made-up weeks, an oracle against a simulator with no idea: top
         fifth and top 2%, a log-score gain of 0 for the constant, the paired difference and
         its se, the disagreements;
       - standings files by week;
       - `ffsim replay`'s summary from weeks already kept.
     - The full suite passes (289 tests).
   - **What's left.**
     - Real standings for one week. The final 13 December standings and November's will add
       real weeks when they come; each week played adds a drawn one.
     - The finish rates aren't calibrated for the shaken fields' lift. It costs each simulator
       about alike, and step 4 compares simulators with each other.
     - A slate player whose slate team isn't their roster team takes the default's draws (AJ
       Dillon on 6 December).
     - Scrimmage's speed is step 2's.
2. **As many slates as the weekly run needs.** Done. Each game is played 25,000 times and its
   plays are dealt out into the 50,000 slates. The weekly run's second run reuses the first's
   season and share fit. On 13 December's slate the two runs took 9.2 minutes on four cores.
   On one core, with slates all their own and a season and fit for each, they would take
   about 55 (from the time a game takes). Measured against a second run of 50,000 slates of
   their own, the dealt slates moved the grades of the same lineups, and the portfolio
   picked, no further. The shared fit didn't flatter the fresh grade.

   - **The options** (`scrimmage/slates.py`, `ffsim/scrimmage_engine.py`).
     - Fewer plays, dealt out (`Season.play(plays=...)`, `deal`). Each game is played that
       many times, and each slate takes one play of each game. Every game's plays are dealt
       in an order of their own, each play to about n / plays slates. A game's players keep
       sharing every play, and a slate's games come from different plays. Scrimmage plays a
       slate's games independently, so the slates hold the games as playing them n times
       would; only slates sharing a play of a game aren't independent. The centring and the
       team draw come after the dealing, each slate drawing its own.
     - The slates are dealt in tenths, each from its own tenth of the plays (`DEAL_PARTS`).
       `ffsim lineups` searches for lineups on the last fifth of the slates and grades them
       on the rest, so those two parts share no plays.
     - `ffsim simulate --plays N`: 25,000 by default (`scrimmage_engine.PLAYS`), or as many as
       `--sims` for slates all their own. A run of 25,000 slates or fewer, like the replay's
       20,000, plays as before.
     - One share fit. The fit is seeded by `--fit-seed` (by default the run's `--seed`) and
       kept for later runs of the same slate in the process (`Season.fits`).
     - One season. Once readied, a season is kept for the process's later runs
       (`season_for`; one season at a time, about a gigabyte). The weekly run's second run
       saves the 1.8 minutes of readying and the 0.5 of fitting. Step 3 gives the fresh run
       the pick's seed as its fit seed.
     - Every core, as step 1 built it (`--workers`): a game takes about 0.65 ms on four cores
       against 2.4 on one.
   - **The measure.** 13 December's last projections (`2026-12-13_v5.csv`, Large Field
     ownership; 12 games, 336 players), 50,000 slates in each run:
     - A and B: slates all their own, seeds 1 and 2 (the seed-to-seed yardstick);
     - C25, C10 and C5: dealt from 25,000, 10,000 and 5,000 plays of each game;
     - F: fresh slates on a season and share fit of their own (seed 6);
     - Fs: the same plays as F, on A's season and fit.

     The same lineups were graded on each run as `ffsim grade` grades them, against one field.
     They were 20,000 lineups drawn from the weekly run's field, and the five portfolios
     `ffsim lineups` picked on A, B and the three C runs. The portfolios used the weekly run's
     options: 150 lineups, 65% exposure, overlap 7, one seed.
   - **Results.**
     - The 20,000 drawn lineups' grades, against A's (B is a second run of slates their own):

       | | B | C25 | C10 | C5 | Fs | F |
       |-|------:|------:|------:|------:|------:|------:|
       | Rank correlation of adjusted ROI | 0.824 | 0.830 | 0.815 | 0.816 | 0.823 | 0.821 |
       | Spread of the difference (points) | 17.3 | 17.1 | 17.9 | 17.6 | 17.4 | 17.3 |
       | Top fifth kept (%) | 70.7 | 71.2 | 70.4 | 70.5 | 70.7 | 69.7 |
       | Top 2% kept (%) | 55.8 | 54.8 | 53.5 | 54.5 | 56.0 | 55.5 |
       | Rank correlation of top-1% rate | 0.991 | 0.991 | 0.991 | 0.990 | 0.992 | 0.991 |
       | Noise: adjusted ROI, top 1%, cash | 1 | 0.96, 1.15, 1.10 | 1.14, 1.10, 1.26 | 1.08, 1.32, 1.46 | 1.02, 0.86, 0.97 | 1.00, 1.08, 1.16 |

     - The noise row is each run's own variance in the grades, over that of a run of slates
       their own. A run's variance comes from the spread of its difference from A; a run of
       slates their own has half the variance of B's difference from A. Fs and F are slates
       of their own too, so they show the measure's precision: within about 0.15 of 1.
       - C25's slates grade as slates their own do (like 44,000 to 52,000 of them).
       - C10's are like 40,000 to 46,000.
       - C5's are like 34,000 to 49,000.
     - The portfolios, against the one picked on A:

       | | P_B | P_C25 | P_C10 | P_C5 |
       |-|------:|------:|------:|------:|
       | Lineups also in P_A | 5 | 9 | 2 | 7 |
       | Player slots shared with P_A (%) | 85.4 | 85.2 | 86.8 | 82.6 |
       | Quarterbacks shared with P_A (%) | 80.0 | 82.0 | 84.7 | 68.0 |
       | Largest exposure gap with P_A (points) | 11.3 | 14.0 | 12.0 | 14.7 |

     - The portfolios picked on A, B, C25 and C10 shared 85 to 87% of their player slots with
       each other. C5's moved further: 68 to 82% of its quarterbacks shared, and exposure gaps
       of up to 21 points.
     - Each portfolio graded on fresh slates (F):

       | | P_A | P_B | P_C25 | P_C10 | P_C5 |
       |-|------:|------:|------:|------:|------:|
       | Expected ROI (%) | +63.2 | +53.6 | +70.5 | +62.7 | +50.1 |
       | Top 1% (%) | 1.82 | 1.85 | 1.92 | 1.85 | 1.79 |
       | Cash (%) | 25.2 | 26.3 | 26.3 | 25.6 | 26.0 |
       | ROI on Fs less ROI on F (points) | −0.9 | −4.1 | −2.1 | −2.5 | +3.4 |

     - The portfolios picked on dealt slates graded within the range of those picked on slates
       their own. C25's graded best, C10's level with A's, and C5's last, near B's.
     - The pick moves with its slates. P_A and P_B were picked on two runs of slates their
       own, and on each run's slates their ROI differs by 6 to 19 points.
     - Sharing the fit and the season didn't flatter the fresh grade. P_A graded no better on
       Fs, which shares A's fit and season, than on F, which has its own: −0.9 points of ROI
       and +0.011 points of top 1%. The other portfolios moved by −4.1 to +3.4 and +0.002 to
       +0.013. The drawn lineups' grades moved as far from A's on Fs as on F or B.
     - The dealt slates keep each player's range and the links between players:
       - each player's spread and 90th and 99th percentiles, averaged over players, came within
         0.3% of A's in every run;
       - a quarterback's link with their top receiver was 0.41 in every run, with the
         opponent's top receiver 0.08, and across games 0.00.
     - A player's 99th percentile moved 0.22 points on average between runs where only the
       plays were new (Fs). It moved 0.31 with a new fit too (B), and 0.44 with the season's
       quality map new as well (F). So the fit and the quality map vary more from run to run
       than 50,000 plays do, though it doesn't show in the grades.
   - **Speed and tests.**
     - On 13 December, four cores:

       | | Slates their own | 25,000 plays | 10,000 | 5,000 |
       |-|------:|------:|------:|------:|
       | A run, share fit included (s) | 426 | 249 | 120 | 87 |
       | The weekly run's two, one season and one fit (min) | 15.5 | 9.7 | 5.4 | 4.3 |

     - Readying the season takes 1.8 minutes, once a process. The share fit takes 0.5, and
       every 1,000 plays of the 12 games about 7.5 seconds.
     - The defaults' two runs were timed as one process: `ffsim simulate` twice, the second
       with the first's fit seed. They took 9.2 minutes (5.7, then 3.5), with 2.7 GB at the
       peak.
     - Each player's mean came within 0.08 points of their projection.
     - `tests/test_slates.py` has 3 new tests:
       - plays dealt into slates: a game's players share each play; every play goes to as
         many slates, give or take one; each tenth has its own plays; two games are dealt
         independently;
       - a week played 60 times and dealt into 150 slates: each slate of a game is one of the
         60 plays, and the games' rows are the 60-play run's;
       - a share fit kept for a later run with the same fit seed: played afresh on it, as a
         run fitting with that seed would be; another seed fits again.
     - `tests/test_replay.py` has 2 new tests and checks the default plays:
       - a season readied once a process, one season at a time;
       - `ffsim simulate` handing Scrimmage its plays and fit seed.
     - The full suite passes (294 tests).
   - **What's left.**
     - The weekly run doesn't run Scrimmage yet. Step 3 runs it with these defaults, the
       fresh run on the pick's fit seed.
     - Only one slate was measured. A slate of more games plays longer, by about its games
       over 12.
     - The fit and the season's quality map are drawn afresh with each run's seed. Seeding
       them by the slate instead would make every run of a slate share them, but the grades
       don't call for it.
     - Two portfolios picked on two runs of 50,000 slates of their own differ by 6 to 19
       points of ROI on the same slates. That noise is the portfolio builder's
       (`ffsim lineups`), not Scrimmage's, and it is there with every simulator.
3. **In the weekly run.** Done. `ffsim week --engine all` builds a set on Scrimmage's slates as
   on the others'. It grades every set on every simulator's fresh slates against one field, and
   ranks the set that does best on average (`compare_week_sets`). `ffsim grade`, `ask` and
   `live` take its simulation file as they take the others'. It was rehearsed on 13 December's
   last projections (`2026-12-13_v5.csv`). The usual run (`both`) waited for step 4, which put
   Scrimmage in it. The first usual run with it was on the next slate, 20 December (below).
   - **The weekly run.**
     - `--engine all` runs the default, hybrid and play-by-play simulators, then Scrimmage
       (`out/week/scrimmage/`). `--engine scrimmage` runs Scrimmage alone. The usual run is as
       it was.
     - Scrimmage's two runs, the pick's and the fresh one, play with step 2's defaults in the
       weekly run's process. The season is readied once. The fresh run reuses the pick's share
       fit: its fit seed is the pick's seed (`--seed`), or one drawn for the week without it.
       Once the fresh run is done the season is let go (`forget_season`), since nothing after
       it plays a game.
     - Without play-by-play or nflverse data (`--pbp-data`, and `--nflverse-data`, new), the
       run skips Scrimmage with a note, as it skips the play-by-play simulator without its data.
     - The comparison calls it the Scrimmage simulator and its set the Scrimmage set.
   - **One field.** The opponent fields were keyed by the whole player table
     (`field._field_key`), and only the default and hybrid simulators' tables carry the
     quarterbacks' links (`qb_link`). So the play-by-play simulator's and Scrimmage's slates
     met fields of their own. They held the same lineups, since the field builder doesn't read
     the links, but were built again: with `--seed`, two more builds in a run of all four, one
     for the pick and one for the grading. The key now leaves `qb_link` out, so every
     simulator's slates of a projections file meet the same fields.
   - **The other commands.**
     - `ffsim lineups`, `grade` and `ask` take Scrimmage's `simulation.npz` as they take the
       others'. Checked on a step 2 run of 13 December: its portfolio graded, and a question on
       Jared Goff with one or two pass catchers answered.
     - `ffsim live` takes no simulator's file. It plays what is left of each game with the
       default simulator, from the projections scaled to the time left
       (`live.simulate_finish`). Scrimmage can't take up a game part-way through, so `live` is
       as it was.
   - **The rehearsal.** `ffsim week 2026-12-13_v5.csv --entries DKEntries_2026-12-10.csv
     --engine all --seed 23`, with the weekly defaults (50,000 slates, 150 lineups, 65%
     exposure at most, overlap 7, the Flea Flicker's field).
     - Each set on each simulator's fresh slates against one field, expected ROI (adjusted), as
       the run reports it:

       | Set | Default | Hybrid | Play-by-play | Scrimmage | Average |
       |-|-:|-:|-:|-:|-:|
       | Default | +36% | +27% | +39% | +24% | +31% |
       | Hybrid | +39% | +88% | +43% | +36% | +52% |
       | Play-by-play | +39% | +38% | +55% | +44% | +44% |
       | Scrimmage | +29% | +28% | +37% | +35% | +32% |

     - The hybrid set did best on average, as in the usual run, and its ranking filled the
       export's 1,499 open entries, leaving the one entry already holding a lineup as it was.
     - The Scrimmage set came third on average, and third on Scrimmage's own fresh slates too,
       behind the play-by-play set (+44%) and the hybrid set (+36%). Raw ROI orders them the
       same way there (50%, 43%, 42%). Graded alone, it showed +47% on the slates it was picked
       on and +42% on fresh ones.
     - The hybrid and play-by-play sets top their own simulators' slates, but the default set
       comes third on the default simulator's (+36%, against +39% for the hybrid and
       play-by-play sets). Two portfolios picked on two runs of one simulator differ by 6 to 19
       points (step 2), so one slate can't tell the portfolio builder's noise from what a
       simulator knows. Step 4 weighs the simulators on real finishes.
     - The sets share few lineups, 1 to 7 of 150 between any two, but most of their players:
       their exposures overlap by 7.0 to 7.6 players of 9, and their quarterbacks by 62% to
       77%. Scrimmage's set is nearest the play-by-play set (7.6 players, 77%).
     - One field: each set's own fresh grading and the comparison gave every lineup the same
       raw ROI, top-1% and cash rates, and the run built two fields, the pick's and the
       grading's. Adjusted ROI moves with the lineups graded together, since the adjustment is
       fitted on them.
   - **Speed and tests.**
     - The rehearsal took 38 minutes on four cores:
       - 13 for the default simulator's part, both fields built;
       - 3 for the hybrid's;
       - 10 for the play-by-play simulator's;
       - 11 for Scrimmage's, 5.4 and 3.2 of them for its two runs;
       - 2 for the comparison.
     - 3.3 GB at the peak, during Scrimmage's runs. The comparison after them took 2.4 at most.
     - Without `--seed`, as the usual run goes, each simulator's pick meets a field of its own,
       built afresh. The default simulator's pick took 6.5 minutes with its field built, the
       others 1.6 to 1.8 with it reused, so without a seed a run of all four would take about
       5 minutes more for each simulator after the first, some 52 minutes in all.
     - `tests/test_ffsim.py` has a new test: the weekly run with every simulator, the
       play-by-play simulator and Scrimmage standing in with the default simulator's draws. It
       checks:
       - the four sets in the comparison;
       - Scrimmage's fresh run on the pick's fit seed, and on one drawn for both runs without
         `--seed`;
       - the season let go;
       - one field for each seed, though only two simulators' slates carry the links;
       - Scrimmage skipped without its data.
     - The full suite passes (295 tests).
   - **The run on the next slate, 20 December.** The usual run (step 4), on ETR's projections
     two days before the games (`2026-12-20_v1.csv`), with the export of 18 December: 11
     contests and 1,445 open entries, none holding a lineup.
     - 309 players matched the slate, in 11 games, 308 of them projected above 0. Scrimmage
       found week 15 of 2026. Its home teams' chances of winning were within 0.03 of the
       moneylines' in nine games of 11, and 0.05 at most (Indianapolis at Tennessee).
     - Each set on each simulator's fresh slates against one field, expected ROI (adjusted):

       | Set | Default | Hybrid | Scrimmage | Average |
       |-|-:|-:|-:|-:|
       | Default | +73% | +69% | +45% | +62% |
       | Hybrid | +69% | +128% | +53% | +83% |
       | Scrimmage | +56% | +61% | +59% | +59% |

     - The hybrid set did best on average, as in both rehearsals, and its ranking filled every
       open entry: all 150 in each 150-entry contest, the best 94 in the one of 94, and the
       best lineup in the one-entry contest.
     - Each set did best on its own simulator's slates. The Scrimmage set came third on
       average, where step 4's rehearsal had it second.
     - It took 38 minutes, with 3.2 GB at the peak, during Scrimmage's first run:
       - 13 for the default simulator's part, building its pick's field and the grading field;
       - 7 for the hybrid's, building its pick's field;
       - 16 for Scrimmage's, building its pick's field, with 5.3 and 3.2 minutes for its two
         runs;
       - 2 for the comparison.
   - **What's left.**
     - `ffsim live` could play the games not yet started with Scrimmage. Those under way would
       stay with the default simulator.
4. **The verdict.** Done on the weeks on hand: Scrimmage joins the usual run, and neither
   current simulator leaves. `ffsim week` now runs the default and hybrid simulators and
   Scrimmage (`--engine usual`, the default). `--engine both` is the usual run before it. The
   verdict is taken again as standings and played weeks come in (`ffsim verdict`). Two tests,
   against the current two simulators:
   - the walk-forward on every week ETR's projections are kept for, once played (weeks 10 to
     14 now, and each week after);
   - the replays on every contest with final standings (6 and 13 December now; November's
     when they come; each week after) and on every drawn week.

   The rule, fixed now, uses the top-1% log score averaged over the replayed weeks, with a
   standard error from the weeks:
   - Scrimmage joins the usual run if its score is no more than one standard error below the
     better current simulator's, and its walk-forward tops stay the best calibrated (the 99th
     percentile's quantile score).
   - A current simulator leaves the usual run if Scrimmage beats it by more than two standard
     errors.
   - Otherwise Scrimmage stays an option (`--engine all`).

   The verdict is taken on the weeks on hand once steps 1 to 3 are done. It is taken again as
   standings and played weeks come in, and the usual run changes only by the rule.
   - **How the rule is read** (`ffsim verdict`, `replay.verdict`).
     - The replayed weeks are weeks 10 to 14 of 2026 with drawn lineups, and weeks 13 and 14
       (6 and 13 December) with real ones too. A week replayed with both counts once, as the
       average of its two scores: its lineups win or lose on the same points, so two sets of
       one week aren't two weeks. That makes five weeks.
     - Each standard error is of a difference, Scrimmage's score less a current simulator's.
       For the replays it is week by week. For the walk-forward it is player-game by
       player-game, with the players of one game moving together (52 games).
     - The best calibrated tops are the 99th percentiles with the lowest quantile score. A
       real score costs 0.99 for each point it lands above the 99th percentile and 0.01 for
       each point below it, averaged over the player-games.
     - The rule's two parts stand apart. A current simulator leaves if Scrimmage beats it by
       more than two standard errors, whether Scrimmage joins or not.
     - Read otherwise, the verdict is the same at both takes (below). With 13 December's real
       lineups:
       - counting each replay as a week of its own (seven), Scrimmage is 0.05 ± 0.18 above the
         hybrid and 0.34 ± 0.18 above the default (1.8 standard errors);
       - on drawn lineups alone, it is 0.04 ± 0.25 below the hybrid and 0.23 ± 0.23 above the
         default;
       - on the two real weeks alone it leads both, by 0.28 and 0.59, but two weeks give no
         standard error worth the name.
   - **The walk-forward**, run again with the code as it is now: `ffsim walkforward --seasons
     2026 --weeks 10 14 --engines default hybrid scrimmage --projections data/raw/projections
     --qb-links --team-spread --out out/wf_etr` (3,000 simulations a week, 13 minutes). It now
     keeps each player's 10th, 50th, 90th and 99th percentiles (`q10` to `q99` in
     `players.csv`) and reports their quantile scores (`walkforward.quantile_score`).

     | Each player's real points (1,259 player-games, 52 games) | Default | Hybrid | Scrimmage |
     |-|-:|-:|-:|
     | CRPS | 2.868 | 2.872 | 2.867 |
     | Above the 99th percentile (ideally 1%) | 4.85% | 3.18% | 2.07% |
     | Quantile score, 99th percentile | 0.314 | 0.278 | 0.237 |
     | – over Scrimmage's (± se) | +0.076 ± 0.016 | +0.041 ± 0.011 | |
     | – 10th, median, 90th | 0.654, 2.014, 1.201 | 0.661, 2.000, 1.196 | 0.655, 2.000, 1.200 |

     - The scores match phase 4 step 4's (0.314, 0.279 and 0.239), which scored the draws
       apart from the walk-forward, on 1,272 player-games.
     - Scrimmage's tops are the best calibrated, 3.7 standard errors better than the
       hybrid's.
     - Its 99th percentiles score best for quarterbacks, running backs, wide receivers and
       tight ends. For defences the default's do (0.149, against 0.170 for the hybrid and
       0.164 for Scrimmage), though no defence scored above any simulator's 99th.
   - **The replays**, step 1's (`out/replay`), with week 14 replayed again on 13 December's
     final standings. The top-1% log score (x1000, against a constant chance; higher is
     better):

     | Week | Default | Hybrid | Scrimmage |
     |-|-:|-:|-:|
     | 10 (15 November) | +0.76 | +1.31 | +1.46 |
     | 11 (22 November) | −0.50 | −0.03 | −1.00 |
     | 12 (29 November) | −1.07 | −1.55 | −1.06 |
     | 13 (6 December): drawn, real, the week | −2.63, −2.13, −2.38 | −2.04, −1.58, −1.81 | −1.90, −1.26, −1.58 |
     | 14 (13 December): drawn, real, the week | −0.29, +0.19, −0.05 | −0.05, +0.26, +0.10 | −0.06, +0.50, +0.22 |
     | Average | −0.65 | −0.39 | −0.39 |

     - Scrimmage beats the hybrid in four weeks of five, and the default in four.
     - On 13 December's real lineups every simulator's chances beat a constant chance, as on
       week 10's drawn ones. Scrimmage's top fifth finished in the top 1% 1.53% of the time,
       against 1.30% for the default's, 1.10% for the hybrid's and 0.97% for all.
     - With the final standings, week 14 is played on the contest's own slate (the players
       its entrants used, on ETR's projections or not) and scored on DraftKings' own points,
       as 6 December was. That moved its drawn lineups' scores too. On the projections' slate
       they were −0.58, −0.12 and −0.18.
   - **The verdict.**
     - Taken first, with week 14's drawn lineups alone: Scrimmage's log score was 0.03 ± 0.25
       below the hybrid's, the better current simulator's, so no more than one standard error
       below it. Its 99th percentiles scored best. So Scrimmage joined the usual run.
     - It beat the default by 0.28 ± 0.24, 1.2 standard errors, and trailed the hybrid, so
       neither left. The hybrid beat the default by 0.32 ± 0.20.
     - Taken again with 13 December's final standings: Scrimmage is level with the hybrid
       (0.00 ± 0.25) and beats the default by 0.26 ± 0.24, 1.1 standard errors. The hybrid
       beats the default by 0.25 ± 0.20. The verdict is the same, and the usual run stays as
       it is.
     - Joining says Scrimmage ranks lineups as well as the better current simulator does, as
       far as five weeks can tell, and has the best calibrated tops. It doesn't say Scrimmage
       ranks them better. No simulator's top-1% chances beat a constant chance yet.
   - **The usual run.**
     - `ffsim week` without `--engine` runs the default and hybrid simulators and Scrimmage
       (`WEEK_ENGINES["usual"]` in `cli.py`). It grades the three sets on every simulator's
       fresh slates against one field, and ranks the set that does best on average, as step
       3's run did with four. Without its data the run skips Scrimmage with a note.
     - `--engine both` runs the default and hybrid simulators alone, the usual run before.
       `--engine all` adds the play-by-play simulator.
     - Rehearsed on 13 December's last projections without `--seed`, as the usual run goes:
       `ffsim week 2026-12-13_v5.csv --entries DKEntries_2026-12-10.csv`, with the weekly
       defaults and the opponent fields kept apart from earlier runs'. Each set on each
       simulator's fresh slates against one field, expected ROI (adjusted):

       | Set | Default | Hybrid | Scrimmage | Average |
       |-|-:|-:|-:|-:|
       | Default | +40% | +29% | +25% | +31% |
       | Hybrid | +35% | +93% | +21% | +50% |
       | Scrimmage | +36% | +38% | +43% | +39% |

     - The hybrid set did best on average, as in step 3's rehearsal. Its ranking filled every
       open entry, leaving the one already holding a lineup as it was.
     - The Scrimmage set came second on average and first on Scrimmage's own slates. In step
       3's rehearsal it came third there. Two picks on one simulator differ by 6 to 19 points
       (step 2), so one slate says little about the sets.
     - It took 39 minutes, with 3.0 GB at the peak, during Scrimmage's runs:
       - 13 for the default simulator's part, building its pick's field and the grading field;
       - 8 for the hybrid's, building its pick's field;
       - 17 for Scrimmage's, building its pick's field, with 5.4 and 3.4 minutes for its two
         runs;
       - 2 for the comparison.
     - `--engine both` took 33 minutes on this slate two days before, and the same two parts
       took 21 here: timings move with the machine. Scrimmage's part took 17 of the 39
       minutes.
   - **Tests.**
     - `tests/test_history.py`: each player's percentiles, kept and scored. The quantile score
       is lowest at a normal's true 99th percentile, `score_week` keeps the percentiles, and
       the report scores them. A walk-forward run before they were kept still reports.
     - `tests/test_replay.py`: the rule on made-up weeks and walk-forwards.
       - Level with the hybrid and with the best tops, Scrimmage joins, and a default it
         beats by far leaves.
       - With the worst tops it stays an option, and the default leaves all the same.
       - More than one standard error below the hybrid, nothing changes.
       - `ffsim verdict` prints and saves the verdict.
     - `tests/test_ffsim.py`: the usual run's three simulators, `both` and `all`, and a
       simulator skipped without its data.
     - The full suite passes (299 tests).
   - **What's left: taking it again.**
     - November's standings add real lineups to weeks 10 to 12, which have ETR's projections
       kept. Delete those weeks' files in `out/replay` first, so `ffsim replay` plays them
       again, as week 14's was for 13 December's final standings. 8 November has no
       projections kept, so it can't be replayed.
     - Each week played: keep its projections at lock in `data/raw/projections` and refresh
       the nflverse data. Then run the walk-forward with the new week (`--weeks 10 N`; weeks
       done are kept) and `ffsim replay` (weeks replayed are kept), then `ffsim verdict`.
     - If the rule changes the usual run, `WEEK_ENGINES["usual"]` changes with it.

### Phase 8: how players' points move together (done; steps 4 and 5 in phase 9)

Phases 3 and 4 made each player's points spread around their projection, and phase 7 put
Scrimmage in the weekly run. What a lineup still needs from it is how players' points move
together, and how far a team's can go: a quarterback with his receivers, the two sides of a
game, a team against its line. That is where Scrimmage still differs most from real games
(known gaps 1, 3, 5 and 6), and stacks are built on it.

What's there already:
- `python -m scrimmage players` (phase 3) replays every 2021–26 game with its players. Around
  their means players' points spread nearly as real ones' do (sd within 0.35 of real for every
  role but the quarterback, 8.01 against 8.51), and 19 of its 26 correlations are within 2 sd
  of real. Most of those that miss are a team's passing or the two sides of a game: the first
  and second wide receivers (+0.019 against +0.079), the quarterback with his second (+0.318
  against +0.358), and the two teams' quarterbacks (+0.111 against +0.179) and first wide
  receivers (+0.029 against +0.090).
- The walk-forward (phase 4) plays past weeks as slates, each player's points centred on their
  projection, and scores players' ranges, 17 pairs and 13 stacks. At phase 4 step 3, 3 of the
  17 pairs were more than two standard errors from real: the quarterback with his second wide
  receiver (+0.273 against +0.327) and with his own defence (−0.048 against −0.100), and the
  first wide receiver with the other defence (−0.114 against −0.166).
- `python -m scrimmage teams` (phase 2) measures how the two teams in a game move together,
  and `check` counts the plays a game on 2025–26.
- Phase 7's verdict: on the contest replays Scrimmage ranks lineups as well as the hybrid
  simulator (0.00 ± 0.25) and has the best calibrated tops of the three, but no simulator's
  top-1% chances beat a constant chance yet.

Measured with `python -m scrimmage players` (step 1) on every 2021–26 game replayed with its
players, over four seeds, with new tables beside its roles and pairs. Each real figure comes
with its standard error (games or team-seasons resampled), each simulated one with the spread
of its seeds:
- a team's passing, game by game: dropbacks, attempts, completions, yards a pass and passing
  yards, how they spread from game to game within a team's season, and how much of the spread
  in yards a pass, completions, interceptions and sacks is beyond what chance gives;
- the quarterback's points: their spread and both tails (under 5 points and 30 or more);
- plays in a game, 2021–24 and 2025–26 apart: each team's plays in regulation, the spread of
  the game's total and of the difference between the two teams, their correlation, and how
  often a game goes to overtime;
- how each role's points go with its team's passing and with the other offence's: its own
  team's dropbacks, yards a pass and points, and the other side's dropbacks and points;
- points by the line: in each band of implied total, the team-games, their points over the
  line, and the points of the defences facing them.

And on slates: the walk-forward (`ffsim walkforward --engines scrimmage`) on every past week
from 2023 on, with players' ranges, the 17 pairs, the stacks and the moneyline check, as phase
4 step 3 measured them.

A change goes in if it closes its misses without opening others, and games look as real as
before: `check`'s classifiers within noise of the step 1 baseline. A change that goes in
reaches the weekly run's Scrimmage set with it. The phase has five steps, fixed now. What the
measure shows beyond them goes to the known gaps.

1. **The measure.** Done. The tables above are in a module of their own
   (`scrimmage/together.py`), and `python -m scrimmage players --seed 0 1 2 3` prints them
   after its roles, lines and pairs. Their first run, `check` on seeds 0 and 1, and the
   walk-forward on every past week from 2023 on, with the engine as it is, are the baseline
   for steps 2 to 4.
   - **The tables** (`scrimmage/together.py`).
     - Each starts from one row per team and game, built from any event log, real or
       simulated. A row holds the team's rush and pass plays (in regulation, and with
       overtime), dropbacks, attempts, targets, completions, passing yards, sacks,
       interceptions and points, and the other side's dropbacks and points. Passing yards are
       completions' own yards, as the official play-by-play counts them. A game counts if it
       has a line.
     - A real figure's standard error comes from 200 resamples of the games. The passing
       table resamples team-seasons instead, since its figures are within each team's season.
       A simulated figure is the average of its seeds', with that average's standard error.
     - A rate's swing beyond chance is its spread from game to game about the team's season
       average, less what chance alone gives. For a share that is p(1 − p) over the game's
       attempts (or dropbacks). For yards a pass it is the spread of one pass's yards over
       the game's attempts.
   - **`players` on several seeds.** `--seed` takes a list. Each seed replays every game
     twice, and the roles, lines and pairs tables pool the seeds. Four seeds on 2021–26 took
     12½ minutes, with four walk-forwards running beside it.
   - **The baseline: a team's passing.** Real games against four seeds, 2021–26 (1,567 games
     with a line, 3,134 team-games):

     | A team-game | Real (± se) | Simulated (± se) |
     |-|-:|-:|
     | Dropbacks | 37.27 ± 0.23 | 37.03 ± 0.03 |
     | – sd within a team's season | 8.02 ± 0.11 | 7.58 ± 0.02 |
     | Targets: sd within a team's season | 7.32 ± 0.10 | 6.79 ± 0.02 |
     | Completions | 21.39 ± 0.18 | 20.99 ± 0.01 |
     | – sd within a team's season | 5.41 ± 0.08 | 4.87 ± 0.01 |
     | Passing yards | 234.6 ± 2.0 | 226.2 ± 0.1 |
     | – sd within a team's season | 68.2 ± 1.0 | 64.4 ± 0.2 |
     | Yards a pass | 7.10 ± 0.05 | 6.88 ± 0.01 |
     | – swing beyond chance (sd) | 0.44 ± 0.12 | 0.58 ± 0.03 |
     | Completion rate: swing beyond chance | 0.032 ± 0.004 | 0.023 ± 0.002 |
     | Sack rate: swing beyond chance | 0.016 ± 0.002 | 0.020 ± 0.0003 |
     | Interception rate: swing beyond chance | 0.003 ± 0.002 | 0.001 ± 0.001 |

     - Real teams' passing swings more from game to game in how much they throw and how much
       they complete. Dropbacks, targets and completions all spread more within a team's
       season, and completion rates swing more beyond chance.
     - Yards a pass doesn't swing more. Within a team's season the engine's swing beyond
       chance is no smaller than real (0.58 against 0.44 ± 0.12).
     - Phase 3 step 1's figures (0.96 against 0.84 in 2025, from a model fitted on 2024–25)
       are nearer what the swing reads about the league's average for the season, which takes
       in how teams differ as well: 0.85 ± 0.16 against 0.70 in 2025, and 0.76 ± 0.08 against
       0.71 over 2021–26.
     - What real teams have more of is how they differ from one another: 0.62 ± 0.06 yards a
       pass between team-seasons beyond chance (sd), against 0.41. In these replays each
       half-season is played with the other half's habits, so a team's level is known only
       as well as half a season shows it.
     - The engine passes for 8.4 yards a game less (226.2 against 234.6). Most of it is
       yards a pass (0.22 less, about 7 yards a game). That splits about evenly between a
       lower completion rate (0.639 against 0.648) and fewer yards a completion (10.78
       against 10.97).
   - **The quarterback's points:**

     | A quarterback's game | Real (± se) | Simulated (± se) |
     |-|-:|-:|
     | Mean | 17.32 ± 0.17 | 16.76 ± 0.04 |
     | sd | 8.52 ± 0.11 | 8.05 ± 0.03 |
     | 10th percentile | 6.98 ± 0.21 | 6.93 ± 0.05 |
     | 90th percentile | 28.66 ± 0.31 | 27.76 ± 0.06 |
     | 99th percentile | 39.60 ± 0.73 | 38.35 ± 0.18 |
     | Under 5 points | 6.0% ± 0.4 | 5.0% ± 0.1 |
     | 30 or more | 7.6% ± 0.5 | 6.7% ± 0.1 |

     Real quarterbacks spread wider at both ends. The 10th percentiles match, but real ones
     have more games under 5 points (6.0% against 5.0%). At the top the gap grows past the
     0.56 points between the averages: 0.9 at the 90th percentile and 1.3 at the 99th.
   - **Plays in a game:**

     | Plays | 2021–24 real | Simulated | 2025–26 real | Simulated |
     |-|-:|-:|-:|-:|
     | Rush and pass plays a game, regulation | 123.2 ± 0.2 | 122.7 | 120.5 ± 0.3 | 122.2 |
     | The game's total, overtime in: sd | 8.48 ± 0.22 | 8.07 | 8.53 ± 0.33 | 7.91 |
     | One team's less the other's: sd | 14.25 ± 0.28 | 14.41 | 14.35 ± 0.49 | 14.54 |
     | The two teams' plays (correlation) | −0.477 ± 0.023 | −0.522 | −0.479 ± 0.038 | −0.543 |
     | – their first downs | −0.174 ± 0.032 | −0.208 | −0.111 ± 0.051 | −0.198 |
     | Overtime | 6.4% ± 0.8 | 5.4% | 5.8% ± 1.0 | 5.4% |

     - On 2025–26 the engine runs 1.7 plays a game too many (gap 1). On 2021–24 it runs 0.5
       too few, and over 2021–26 as many as real (122.5 against 122.3). `check` reads 121.9
       and 122.0 on 2025–26 (seeds 0 and 1), against 120.5.
     - In both eras the game's total spreads too little, and the two teams' plays go apart
       too much (gap 3). The simulated figures' standard errors are at most 0.17 plays, 0.016
       for a correlation and 0.3% for overtime.
   - **How each role goes with the passing on both sides.** The correlation of a role's
     points with its team's dropbacks, yards a pass and points, and with the other side's
     dropbacks and points. These 10 of the 30 are more than two standard errors from real:

     | Role | With | Real (± se) | Simulated |
     |-|-|-:|-:|
     | Quarterback | own yards a pass | +0.552 ± 0.014 | +0.588 |
     | Quarterback | own points | +0.644 ± 0.011 | +0.668 |
     | Quarterback | the other side's dropbacks | +0.160 ± 0.020 | +0.117 |
     | Running back 1 | the other side's dropbacks | +0.123 ± 0.019 | +0.075 |
     | Wide receiver 1 | the other side's dropbacks | +0.089 ± 0.017 | +0.029 |
     | Wide receiver 2 | the other side's dropbacks | +0.085 ± 0.018 | +0.030 |
     | Wide receiver 2 | the other side's points | +0.100 ± 0.017 | +0.061 |
     | Tight end 1 | own dropbacks | +0.249 ± 0.017 | +0.198 |
     | Defence | own dropbacks | −0.304 ± 0.014 | −0.256 |
     | Defence | own yards a pass | +0.075 ± 0.019 | +0.028 |

     - In real games a team's players score more when the other side drops back more. The
       quarterback, the first running back and the first two wide receivers all go with the
       other side's dropbacks more than the engine's do. The two sides of a game go together,
       which the pairs miss too (below).
     - The engine's quarterbacks follow their team's yards a pass and points more closely
       than real ones.
     - The simulated figures' standard errors are 0.007 or less.
   - **Points by the line.** One band of implied points parts from real:

     | Teams implied at 16 or fewer (172 team-games) | Real (± se) | Simulated (± se) |
     |-|-:|-:|
     | Points over the line | −0.16 ± 0.63 | +1.73 ± 0.33 |
     | 10 points or fewer | 41.3% ± 3.9 | 28.0% ± 1.7 |
     | The defence facing them: points | 9.56 ± 0.42 | 8.60 ± 0.12 |

     The other six bands are within two standard errors of the difference. The widest gap
     among them is at 25 to 28 points: +1.12 ± 0.41 over the line, against +0.25 ± 0.18 (1.9
     standard errors).
   - **Roles and pairs over four seeds.**
     - Real quarterbacks' sd is 8.52 against 8.05; every other role's is within 0.31.
     - 21 of the 26 pairs are within two standard errors of real. Three miss clearly:
       - the first and second wide receivers (+0.010 against +0.078 ± 0.019);
       - the quarterback with the other team's first running back (−0.012 against +0.050 ±
         0.017);
       - the first wide receiver with the other defence (−0.163 against −0.204 ± 0.016).

       Two miss by 2.0 standard errors: the quarterback with his second wide receiver
       (+0.323 against +0.360 ± 0.019) and the two quarterbacks (+0.125 against +0.181 ±
       0.028).
   - **The walk-forward**: `ffsim walkforward --seasons Y --engines scrimmage`, one run for
     each season of 2023–26, at 3,000 simulations a week. That is weeks 1 to 18, and 2026's
     to week 14: 68 weeks, 1,005 games and 21,241 player-games. It took about 90 minutes for
     each full season, four at once.

     | The walk-forward, 2023–26 | Now | Phase 4 step 3 |
     |-|-:|-:|
     | Players: CRPS | 3.328 | 3.328 |
     | Pairs: from real, on average | 0.022 | 0.022 |
     | – more than 2 se off | 3 | 3 |
     | Stacks: CRPS | 10.185 | 10.206 |
     | – below the 10th percentile | 9.0% | 9.0% |
     | – above the 90th | 12.3% | 12.5% |
     | – above the 99th | 1.72% | 1.81% |
     | – with a bring-back: above the 90th | 11.5% | 11.6% |

     - Phase 4 step 3's run had the weeks played then (23,834 stack-games, against 24,216
       now).
     - Players land 8.7% of the time below their 10th percentile, 10.9% above their 90th and
       1.34% above their 99th (ideally 10%, 10% and 1%). The 99th percentiles' quantile
       score is 0.258. Quarterbacks land 11.5% below their 10th and 12.3% above their 90th:
       their ranges are too narrow at both ends, as in the replays.
     - The pairs that miss (real ± 2 se) are the same three as at phase 4 step 3 (+0.273,
       −0.048 and −0.114 then):
       - the quarterback with his second wide receiver, +0.274 against +0.326 ± 0.041;
       - the quarterback with his own defence, −0.047 against −0.101 ± 0.045;
       - the first wide receiver with the other defence, −0.116 against −0.169 ± 0.044.

       The first and second wide receivers come just inside (−0.011 against +0.031 ±
       0.045). The two quarterbacks are 1.5 standard errors off (+0.137 against +0.169 ±
       0.044).
     - Stacks' tops are too thin. Real stacks (24,216 stack-games) land above their 90th
       percentile 12.3% of the time, and above their 99th 1.72% (ideally 10% and 1%).
     - The moneyline check, on 1,005 games: Scrimmage gives the home team 0.546 on average,
       the moneyline 0.548, and home teams won 0.541. Both score a Brier of 0.211, and in
       each band of the moneyline the two are at most 0.032 apart. Scrimmage's teams score
       0.12 to 0.13 points under their implied totals.
   - **`check` (AUC, seed 0 / seed 1):** games 0.574 / 0.579 (± 0.021 / 0.040 over folds),
     drives 0.574 / 0.579 (± 0.008 / 0.010), plays 0.599 / 0.604 (± 0.013 / 0.010). Phase 5
     step 5 read 0.591 / 0.639, 0.571 / 0.573 and 0.595 / 0.604.
   - **Tests** (`tests/test_together.py`, 9 tests).
     - A team-game's counts from made-up logs, simulated and real: completions' own yards,
       targets, and plays in regulation and with overtime. Games without a line are left
       out.
     - A swing of 1.0 yards a pass beyond chance is found again, and none where there is
       none.
     - Standard errors come from resamples and from seeds.
     - The two teams' plays, the bands of the line with the defences facing them, the links,
       and both tails of the quarterback's points.
     - Each seed's games are kept apart.
     - The full suite passes (308 tests).
2. **A team's passing day.** Done. Each game now moves how each offence's dropbacks end by
   draws of their own (`models.ENDING_DAY_SD`): its passes thrown at or behind the line, those
   thrown 20 or more yards, its sacks and its scrambles. The first two go against each other
   and the last two together, as they do within real teams' seasons. Its quality on dropbacks
   and on runs moves by small draws that go with its game plan, so a team that throws more
   than its habit that day passes a little better and runs a little worse (`PASS_DAY_SD`,
   `RUN_DAY_SD`). Over four seeds the
   quarterback's points spread more (sd 8.19 against 8.05; real 8.52), with more big games
   (30 or more in 7.3% of games against 6.7%; real 7.6%). Of the 45 figures more than two
   standard errors from real at step 1, 11 come inside, and 2 go outside by less than their
   own noise. Larger passing and running days would close more of the link with the plan, but
   the QualityMap prices them by taking quality off every offence, and interceptions rise
   beyond real ones'.

   - **Where real passing days differ.** `players` replays of every 2021–26 game on seed 0,
     against real games. Each part's swing from game to game within a team's season beyond
     chance, given the situation (down, distance, field, score and time). Chance comes from
     shuffling each team-season's plays among its games:

     | A team-game's swing beyond chance (sd) | Real (± se) | Step 1 | Now |
     |-|-:|-:|-:|
     | Dropback share | 0.044 ± 0.002 | 0.039 | 0.039 |
     | – on early downs | 0.034 ± 0.004 | 0.049 | 0.048 |
     | – in the late windows | 0.088 ± 0.004 | 0.056 | 0.052 |
     | Share of passes thrown at or behind the line | 0.033 ± 0.003 | 0.016 | 0.030 |
     | Share thrown 20 or more yards | 0.022 ± 0.003 | 0.009 | 0.022 |
     | Air yards an attempt | 0.88 ± 0.08 | 0.34 | 0.75 |
     | Scrambles a dropback | 0.017 ± 0.002 | 0.008 | 0.016 |
     | Sacks a dropback | 0.016 ± 0.002 | 0.021 | 0.021 |
     | Completion, given the depth | 0.023 ± 0.005 | 0.022 | 0.024 |
     | Yards after the catch, given the depth | 0.61 ± 0.07 | 0.35 | 0.50 |
     | Yards a pass, given the depth | 0.50 ± 0.09 | 0.69 | 0.65 |
     | Run success | 0.030 ± 0.005 | none | 0.022 |

     - How real teams' dropbacks end swings about twice as much as the engine's did. Between
       the ways they end, a real day with more passes behind the line has fewer deep ones
       (−0.56 ± 0.12 beyond chance), and sacks go with scrambles (+0.54 ± 0.20). The ending
       draws are sized and correlated so that the replays swing as real games do. Their sack
       entry is phase 3 step 6's draw (0.30), which already swung more than real sacks.
     - Completions given the depth already swung as much as real ones, and yards a pass given
       the depth more (0.69 against 0.50), though yards after the catch less (0.35 against
       0.61). So no draw on how passes end was wanted for its own sake.
     - Within a team-game, a real team that throws more than its situation says completes more
       of its passes (correlation of residuals +0.142) and runs worse (run success −0.122),
       while its points over the line don't move (+0.014). At step 1 the engine's read +0.026,
       +0.001 and +0.018; now +0.034, −0.021 and +0.011.
     - The two offences in a game barely share a day: their dropback shares' residuals go
       together +0.03 in real games (−0.03 in the engine), their completions +0.08 (+0.01).
       Nothing is drawn for both.
     - A real team's dropback share swings more in the late windows (0.088 against 0.056), and
       its lean there goes with its lean on early downs (+0.142 against +0.034).
   - **The options** (`scrimmage/engine.py`, `models.py`).
     - Ending draws (`GameModel.ending_day_sd`, `ending_day_corr`): log-odds shifts to each
       offence's ending habits, one per game, correlated, each centred at the league's share
       (`ENDING_RATES`), so a team's shares over games stay its habits'. They replace
       `sack_game_sd`: the sack draw is now their sack entry.
     - A passing day (`pass_day_sd`, `pass_day_plan`): a draw on the offence's quality on its
       dropbacks, correlated with its game plan's draw. A running day (`run_day_sd`,
       `run_day_plan`): one on its quality on runs, the plan going against it.
     - The game plan carried into the late windows as well. On two seeds it moved the pairs
       both ways (from 5 off to 2 with the endings alone, from 3 to 6 with the passing day),
       and it was left out.
   - **Choosing them.** Each option replayed every 2021–26 game on four seeds, against step
     1's tables on the same seeds. These are the figures more than two standard errors from
     real, of 26 pairs, 37 of a team's passing, 7 of the quarterback's, 21 of plays in a game,
     30 links and 28 by the line:

     | Four seeds | Pairs | Passing | Quarterback | Plays | Links | By the line | All |
     |-|-:|-:|-:|-:|-:|-:|-:|
     | Step 1 | 5 | 16 | 4 | 6 | 10 | 4 | 45 |
     | Endings, passing day 0.10, running day 0.08 | 3 | 18 | 4 | 3 | 7 | 4 | 39 |
     | Endings, passing day 0.10 | 5 | 16 | 3 | 5 | 8 | 3 | 40 |
     | Endings, passing day 0.07, running day 0.055 | 4 | 15 | 2 | 7 | 6 | 2 | 36 |

     - The first opens interceptions: 0.790 a game against 0.772 at step 1 (real 0.755 ±
       0.017; 2.07 standard errors, and 2.27 on the rate). A team that throws more on the days
       it passes better scores more over a season, and the QualityMap takes that back off
       every offence's quality. It shows at each depth: 0.0226 interceptions a pass thrown 1 to
       19 yards against 0.0215, and 0.0662 thrown 20 or more against 0.0606. It opens the
       quarterback's 30-point games too (2.00 standard errors), and the points of the
       defences facing teams implied at 22 to 25 (2.34).
     - The last goes in. The two it puts outside moved by less than their own noise: the first
       wide receivers on the two sides (+0.036 against +0.043; real +0.090 ± 0.026, 2.07
       standard errors), and the two teams' first downs (−0.210 against −0.205; real −0.152 ±
       0.027, 2.15 standard errors; the simulated figures' standard error is 0.010).
   - **What it closes** (four seeds; real ± se, step 1, now):
     - The quarterback: sd 8.52 ± 0.11, 8.05, 8.19. 90th percentile 28.66 ± 0.31, 27.76,
       28.18. 30 points or more 7.6% ± 0.5, 6.7%, 7.3%. Under 5 points 6.0% ± 0.4, 5.0%,
       5.2%.
     - Pairs: the quarterback with his second wide receiver +0.360 ± 0.019, +0.323, +0.333.
       The two quarterbacks +0.181 ± 0.028, +0.125, +0.133.
     - A team's passing: its completion rate's swing beyond chance 0.032 ± 0.004, 0.023,
       0.025. Its spreads within a season move toward real ones without reaching them:
       dropbacks 8.02, 7.58, 7.61; completions 5.41, 4.87, 4.97; passing yards 68.2, 64.4,
       65.3. Interceptions 0.755 ± 0.017 a game, 0.772, 0.774.
     - Links: the quarterback with the other side's dropbacks +0.160 ± 0.020, +0.117, +0.130.
       The first running back with them +0.123 ± 0.019, +0.075, +0.086. The second wide
       receiver with the other side's points +0.100 ± 0.017, +0.061, +0.067. The defence with
       its own offence's yards a pass +0.075 ± 0.019, +0.028, +0.049.
     - By the line: teams implied at 16 or fewer score 1.08 ± 0.32 over their lines (step 1
       1.73 ± 0.33; real −0.16 ± 0.63). The defences facing them score 8.95 ± 0.13 points
       (8.60 ± 0.12; real 9.56 ± 0.42).
     - Still off: the first and second wide receivers (+0.019 against +0.078 ± 0.019), the
       quarterback with the other first running back (+0.001 against +0.050 ± 0.017), the
       first wide receiver with the other defence (−0.162 against −0.204 ± 0.016), a team's
       spreads within its season, its yards a pass (6.88 against 7.10), and plays (step 3).
   - **Where the shortfall in yards comes from.** In part, where possessions start. The
     engine's start 69.4 yards from the goal line on average, real ones 70.9. In replays of
     2021–23 they start 2.2 to 2.6 yards nearer, in 2024 0.8, in 2025–26 0.2 to 0.4: kickoffs
     are drawn from 2025–26's plays (`recent_seasons`), under the new kickoff rules, for every
     season. So replays of older seasons reach their lines' points on fewer yards. (The
     walk-forward and the weekly run fit each season on the four before it, with the last two's
     kickoffs.) The engine's
     games also have more possessions (20.79 against 20.55) with fewer rush and pass yards
     each (31.4 against 32.7). The rest is yards a pass: 0.19 to 0.30 short in every season
     from 2022 on (in 2021 as many as real), with fewer yards after the catch (gap 6).
   - **`check`** (AUC, seed 0 / seed 1): games 0.608 / 0.576 (± 0.013 / 0.030 over folds),
     drives 0.575 / 0.568 (± 0.007 / 0.008), plays 0.603 / 0.600 (± 0.006 / 0.008). Step 1
     read 0.574 / 0.579, 0.574 / 0.579 and 0.599 / 0.604. What gives the games away is what
     did: plays, timeouts in the last two minutes and penalties.
   - **The walk-forward**, as at step 1 (`ffsim walkforward --seasons Y --engines scrimmage`,
     each season of 2023–26, 3,000 simulations a week), on the 68 weeks step 1 played. Its run
     also took in 2026's week 15, this weekend's, whose games have lines in the schedule now
     but no scores. The players had no stats, but the defences were scored, as if each had
     allowed 35 points or more (−4), so that week is left out here. Since then a game without a
     final score has no defence points (`history.defence_games`).

     | The walk-forward, 2023–26 | Step 2 | Step 1 |
     |-|-:|-:|
     | Players: CRPS | 3.328 | 3.328 |
     | – below the 10th percentile | 8.7% | 8.7% |
     | – above the 90th | 11.0% | 10.9% |
     | – above the 99th | 1.31% | 1.34% |
     | Quarterbacks: below the 10th | 11.4% | 11.5% |
     | – above the 90th | 12.4% | 12.3% |
     | Pairs: from real, on average | 0.021 | 0.022 |
     | – more than 2 se off | 3 | 3 |
     | Stacks: CRPS | 10.186 | 10.185 |
     | – below the 10th percentile | 9.0% | 9.0% |
     | – above the 90th | 12.3% | 12.3% |
     | – above the 99th | 1.76% | 1.72% |
     | – with a bring-back: above the 90th | 11.4% | 11.5% |
     | Moneyline: Brier score | 0.211 | 0.211 |

     - Nothing moves beyond noise. On a slate each player's points are centred on the
       projection and spread to its range (phase 4 steps 2 and 3). The same three pairs miss,
       the quarterback with his second wide receiver by a little less (+0.277 against +0.274;
       real +0.326 ± 0.041).
     - Simulated teams score nearer their lines: 0.03 under at home and 0.04 over away, against
       0.13 and 0.12 under at step 1.
   - **Tests** (`tests/test_scrimmage.py`, `tests/test_describe.py`).
     - A larger sack entry in the ending draws spreads an offence's sacks more from game to
       game at the same share of dropbacks.
     - With the passing and running days, an offence that throws more that day completes more
       and gains less a carry.
     - The ending draws spread the shares thrown behind the line and deep, against each other,
       at the same shares over games.
     - The fit plays the constants.
     - The test of how quality changes the way plays end holds quality still, now without the
       passing and running days too.
     - The round trip of play-by-play files (phase 5 step 5) drew a flag on a sack in the end
       zone, "SAFETY NULLIFIED by Penalty", which the parser didn't read. Its simulated text
       had the flag alone, so it read as before the snap, as the 9 flags phase 5 step 5 found
       did. The parser reads it now. The writer moves it to the simulated spot and keeps the
       wiped-out safety only where the sack still reaches the end zone. The forms those 9
       came from are still unread.
     - The full suite passes (311 tests).
3. **Plays in a game.** Done. A play now takes as long as real plays do where the clock stops
   after it (`models.DURATION_BASE`, `DURATION_RETURN`, fitted to 2021–26's plays): 5.5 seconds
   on average, where the engine's took 5.2. Each play's seconds spread about that average as
   real ones do, wide and with a long tail (`DURATION_LOG_SD`), where the engine's kept within
   about a second of it. Over eight seeds 2025–26's games run 121.7 rush and pass plays in
   regulation, against 122.3 at step 2 (real 120.5 ± 0.3). 2021–24's, replayed with a model
   fitted on those seasons alone, run 123.8 against 124.3 (six seeds; real 123.2 ± 0.2). The
   rest of the measure moves within its noise, and `check`'s plays classifier tells real plays
   from simulated ones less well than before (0.579 and 0.593 on two seeds, where no step
   before read below 0.592). Play pools weighted toward recent seasons would have moved plays
   by about 0.1 a game, and were not built. The late windows' part, a defence far down
   stopping the clock against a kneel-down, played the last two minutes of those games as
   real ones go but added plays, and was left out. What is left goes to gaps 1 to 3.

   - **Where real 2025–26's plays went.** Every regulation snap of 2021–26, split by what the
     clock did after it (`check`'s 2025–26 games on seed 0 for the engine at step 2):

     | Regulation, a game | Real 2021–24 | Real 2025–26 | Engine, 2025–26 |
     |-|-:|-:|-:|
     | Rush and pass plays | 123.2 | 120.5 | 122.1 |
     | Seconds from one to the next | 26.79 | 27.13 | 26.82 |
     | – after a play that leaves the clock running | 35.60 | 36.02 | 35.94 |
     | – after one that stops it | 12.72 | 12.70 | 12.23 |
     | Plays that stop the clock | 36.2% | 35.8% | 36.1% |
     | Plays out of bounds | 13.4 | 12.3 | 12.9 |
     | Kickoffs' seconds | 18.3 | 47.1 | 46.5 |
     | Penalties' seconds | 99.6 | 103.0 | 97.9 |
     | Kneel-downs' seconds | 17.9 | 21.5 | 28.2 |
     | On the clock at the quarters' last snaps | 82.5 | 76.1 | 66.9 |

     - Real 2025–26 offences ran 2.7 plays fewer than 2021–24's. About 1.1 of them went to
       kickoffs (29 seconds a game more under 2025's kickoff rules, with more kicks returned)
       and about 1.5 to slower play, mostly after plays that leave the clock running.
     - How plays turn out barely changed between the two: completions 64.9% of passes against
       64.4%, plays out of bounds 10.8% against 10.2%, scrambles 4.8% of dropbacks against
       5.2%. Pools weighted toward 2025–26 would have moved plays by about 0.1 a game.
     - The engine's pace after running plays and its kickoffs are 2025–26's already
       (`recent_seasons`). Of its 1.6 extra plays, 0.6 came from plays that stop the clock
       taking 5.2 seconds where real ones take 5.5, 0.6 from more of its plays stopping the
       clock (more incompletions, more plays out of bounds late in halves), 0.2 from slightly
       shorter waits after running plays, and 0.2 from the time between them (penalties,
       quarter ends; its kneel-downs go the other way).
   - **How long a play takes.** Least squares of `play_duration`'s form on the plays after
     which the clock stopped at once, with no two-minute warning between (seconds):

     | Snap to whistle | Real 2021–24 | Real 2025–26 | Real 2021–26 | Step 2 |
     |-|-:|-:|-:|-:|
     | A run | 4.79 | 4.57 | 4.72 | 4.6 |
     | A completion | 5.39 | 5.31 | 5.37 | 5.0 |
     | An incompletion | 5.02 | 5.03 | 5.02 | 4.7 |
     | A sack | 4.84 | 5.02 | 4.90 | 5.8 |
     | A scramble | 7.73 | 7.59 | 7.69 | 6.3 |
     | Each yard beyond the first ten | 0.10 | 0.10 | 0.10 | 0.10 |
     | The ball changing hands | 3.51 | 3.46 | 3.49 | 3.2 |

     - The two eras agree, so the constants are 2021–26's. With them the engine's own plays
       that stop the clock take 5.50 seconds in replays of 2021–24 and in 2025–26's (real 5.50
       and 5.48), and 5.54 and 5.60 in the last two minutes of each half (real 5.39 and 5.51).
     - Around those averages real plays' seconds spread wide, with a long tail, where the
       engine drew each play's as its average and a normal draw of 0.9 seconds. Incompletions
       by the whole-second clock (2025–26; the engine's on seed 0):

       | Incompletions' seconds, 2025–26 | 3 | 4 | 5 | 6 | 7 | 8 or more | sd |
       |-|-:|-:|-:|-:|-:|-:|-:|
       | Real | 13.0% | 27.5% | 26.5% | 16.5% | 8.4% | 7.0% | 1.59 |
       | Step 2 | 8.9% | 31.4% | 38.2% | 17.4% | 3.0% | 0.2% | 1.00 |
       | The new averages | 4.8% | 23.2% | 40.0% | 25.3% | 5.8% | 0.5% | 1.00 |
       | Their spread too | 11.5% | 26.8% | 27.6% | 17.7% | 9.2% | 5.9% | 1.47 |

       The spread is the average times a log-normal factor of mean 1 whose log has sd 0.28
       (`DURATION_LOG_SD`). Real plays' seconds spread about 0.32 on that scale around the
       fitted averages, part of it the clock's whole seconds; 0.28, put through the same
       clock, gives real's shares. With it the engine's completions spread with sd 2.06
       seconds and its runs with 1.80 (real 1.96 and 2.17; with the normal draw 1.60 and 1.49).
     - Where the clock runs on after a play, the wait drawn after it is measured beyond the
       play's average seconds (`models.fit`), so the two together take as long as real ones.
       But the waits after runs and completions come from one pool, where real ones differ:
       within the pool's quarters, score groups and tempos, the seconds from an in-bounds run
       to the next snap spread with sd 5.42 and from a completion with 6.34, the engine's with
       6.18 both (2025–26, seed 0). Real offences go to the line without a huddle after 18.0%
       of those completions and 8.4% of those runs, the engine's after 14.8% and 9.9% (gap 1).
   - **The game's total and the late windows.** The variance of a game's plays beyond its
     lines and season, split by when they come (seed 0 at step 2; the last 2:00 of the first
     half and the last 5:00 of the second are the late windows):

     | Variance of a game's plays | Real | Engine |
     |-|-:|-:|
     | All | 69.3 | 61.5 |
     | Normal times | 31.0 | 29.8 |
     | The late windows | 22.6 | 20.2 |
     | Overtime | 12.6 | 12.3 |
     | The late windows with overtime (twice the covariance) | 6.5 | 2.6 |
     | Normal times with the late windows | −1.7 | −2.3 |
     | Normal times with overtime | −1.7 | −1.0 |

     - Most of what's missing is close games' back-and-forth. Real games go to overtime 6.25%
       of the time (the engine 4.9% on this seed). Those bound for it run 17.1 plays from 5:00
       of the fourth quarter (the engine 14.9) on 3.61 possessions (3.19), with 1.66 scores
       after 5:00 (1.41), 0.92 of them touchdowns (0.64). In games within 1 to 8 points at
       5:00 the side behind scores 3.54 points from then on (3.32), and 10.2% go to overtime
       (7.7%). In their last two minutes the side ahead at 5:00 runs 2.77 plays (2.37), 62% of
       them dropbacks (55%). This is gap 2's late back-and-forth.
     - Defences call 1.12 to 1.18 timeouts a game between 5:00 and 2:01 (real 0.93 to 0.95)
       and 0.61 in the last two minutes (real 0.68 in 2021–24, 0.84 in 2025–26). Down 9 or
       more in the last two minutes, a real defence calls one on 20 to 21% of its chances, the
       engine's on 4 to 5%: its kneel rule has a defence two scores down concede, so a leader
       up 9 to 16 kneels early. In games 9 to 16 points apart at 5:00 the leader's last two
       minutes have fewer plays (0.89 a game against 1.17) and more kneel-downs (1.59 against
       1.37), with fewer timeouts (0.76 against 1.07). Real 2025–26 defences tied or up 1 to 8
       also call more timeouts in the last two minutes than 2021–24's (62.5% and 29.9% of their
       chances against 48.6% and 21.8%).
   - **The options** (`models.py`, `engine.py`).
     - Play lengths: `DURATION_BASE` and `DURATION_RETURN` fitted to 2021–26's plays, as above.
     - Their spread, with them: each play's seconds the average times the long-tailed factor
       (`DURATION_LOG_SD`), in place of the normal draw.
     - Defences down 9 to 16 stopping the clock against a kneel-down, and the leader counting
       their timeouts before kneeling (the kneel rule's two scores taken from 8 points to 16).
     - Play lengths and defences down 9 to 16 together.
   - **Choosing them.** Each option replayed every 2021–26 game on four seeds, against step 2
     on the same seeds. The figures more than two standard errors from real:

     | Four seeds | Pairs | Passing | Quarterback | Plays | Links | By the line | All | Plays a game, 2025–26 |
     |-|-:|-:|-:|-:|-:|-:|-:|-:|
     | Step 2 | 4 | 15 | 2 | 7 | 6 | 2 | 36 | 122.27 |
     | Play lengths | 5 | 15 | 5 | 6 | 7 | 3 | 41 | 121.51 |
     | Play lengths and their spread | 4 | 15 | 4 | 8 | 7 | 2 | 40 | 121.55 |
     | Defences down 9 to 16 | 5 | 15 | 5 | 8 | 7 | 5 | 45 | 122.40 |
     | Play lengths and defences | 6 | 16 | 3 | 8 | 8 | 3 | 44 | 121.96 |

     - Defences down 9 to 16 bring the last two minutes of those games to real ones (seed 0:
       the leader's plays 1.14, its kneel-downs 1.43 and the timeouts 1.03), and a defence down
       9 or more calls a timeout on 24 to 29% of its chances (real 20 to 21%). But they add
       plays, this step's miss: over 2021–26 122.79 a game against 122.53, and with the play
       lengths 0.45 more in 2025–26 than those alone. And the game's total spreads no more
       (8.07 against 8.08). They stay out.
     - The quarterback rows moved by their noise: on four seeds more (4 to 7) the play lengths'
       quarterback scores 16.87 points a game and step 2's 16.80, where seeds 0 to 3 gave 16.65
       and 16.85. Over all eight:

       | Eight seeds | Pairs | Passing | Quarterback | Plays | Links | By the line | All | Mean distance (se) |
       |-|-:|-:|-:|-:|-:|-:|-:|-:|
       | Step 2 | 4 | 15 | 3 | 7 | 6 | 3 | 38 | 1.55 |
       | Play lengths | 4 | 14 | 3 | 6 | 7 | 3 | 37 | 1.59 |
       | Play lengths and their spread | 5 | 15 | 4 | 7 | 7 | 2 | 40 | 1.60 |

       The same code moves these by its noise: step 2 on seeds 0 to 3 and then on 4 to 7 counts
       36 and 40, at 1.52 and 1.60 standard errors from real on average; the play lengths 41 and
       40 (1.65 and 1.56), with their spread 40 and 40 (1.66 and 1.57).

       Against step 2 the play lengths bring five inside: the two teams' first downs, the
       quarterback with his own points, the two first wide receivers, the completion rate's
       swing beyond chance and the chance part of yards a pass's. Four go outside. Completions a
       game, as fewer plays give (20.93 against 21.03; real 21.39 ± 0.18). And three by moves
       that the replay of 2021–24 below doesn't repeat: the second wide receiver with the other
       side's points (+0.063 against +0.071; real +0.100 ± 0.017), the defence with its own
       offence's yards a pass (+0.034 against +0.050; real +0.075 ± 0.019), and the first wide
       receiver with his defence (−0.063 against −0.049; real −0.016 ± 0.017), as the
       quarterback and first running back with theirs move toward real.
     - Their spread came last, from `check` (below): with every play's seconds centred on real
       ones', the plays classifier read the play lengths' plays more easily than step 2's, by
       the narrow spread about those averages. Against the play lengths alone, on the same eight
       seeds, it brings three inside: the first wide receiver with his defence (−0.044; real
       −0.016 ± 0.017), the defence with its own offence's yards a pass (+0.049; real +0.075 ±
       0.019) and teams whose lines imply 16 or fewer points, now 1.02 over them (1.25; real
       0.16 under, ± 0.63). Six go outside, three of them by less than a fifth of their standard
       error. The other three: the quarterback with the other side's quarterback (+0.124
       against +0.144; real +0.181 ± 0.028), the two first wide receivers (+0.023 against
       +0.038; real +0.090 ± 0.026), and the two teams' first downs, back where step 2 had them
       (−0.209 against −0.188 and −0.212; real −0.152 ± 0.027).
     - The measure plays 2021–24 with a model fitted on 2021–26, whose kickoffs and pace are
       2025–26's, worth about 2.6 plays a game fewer than 2021–24's own. So its 2021–24 row reads
       short of real when the clock is right (122.34 a game against 122.65 at step 2; real
       123.16 ± 0.23). Replayed with a model fitted on 2021–24 alone (its recent seasons
       2023–24; six seeds), step 2 runs 124.29 plays a game there, the play lengths 123.72 and
       with their spread 123.75 (real 123.16 ± 0.22; on 2023–24's games 124.21, 123.57 and
       123.70, real 122.87 ± 0.31). There too the rest moves within its noise (1.17, 1.17 and
       1.15 standard errors from real on average). Of the 19 figures more than two standard
       errors out at step 2, with the spread 3 come inside and 5 go outside. The most is a
       team's dropbacks' spread within its season (7.59 against 7.77; real 8.01 ± 0.13), which
       over all eight seeds of 2021–26 moved less (7.55 against 7.61; real 8.02 ± 0.11).
     - The play lengths and their spread go in: the lengths close this step's miss, the spread
       brings `check` back, and the measure stays within its noise.
   - **What it closes** (eight seeds; real ± se, step 2, now):
     - Plays a game in regulation: 2025–26 120.50 ± 0.32, 122.26, 121.66; over 2021–26 122.34 ±
       0.18, 122.53, 122.13.
     - How long each play takes where the clock stops after it, on average and in its spread
       (above), and with it `check`'s plays.
     - Still off: 2025–26's plays, by 1.2 a game; the game's total, which spreads too little
       (sd 8.09; step 2 8.06, real 8.59 ± 0.19); the two teams' plays and first downs, which go
       apart more than real ones (−0.520 and −0.209; step 2 −0.524 and −0.212, real −0.469 ±
       0.021 and −0.152 ± 0.027); and overtime, in 5.3% of games (5.5%; real 6.3% ± 0.6). By
       season the misses are largest in the slower of the two seasons whose pace the engine
       draws together: 2025 (2.1 plays a game over; 27.32 seconds a play, 2026 26.88) and,
       replayed with 2021–24's fit, 2024 (2.0 over; 27.03, 2023 26.73).
   - **`check`** (AUC, seed 0 / seed 1): games 0.588 / 0.601 (± 0.017 / 0.015 over folds),
     drives 0.570 / 0.580 (± 0.012 / 0.009), plays 0.579 / 0.593 (± 0.012 / 0.013). Step 1 read
     0.574 / 0.579, 0.574 / 0.579 and 0.599 / 0.604, and step 2 0.608 / 0.576, 0.575 / 0.568 and
     0.603 / 0.600. The play lengths alone read 0.611 / 0.635, 0.577 / 0.575 and 0.611 / 0.606.
     At every step a play's seconds give the plays away most: by 0.077 and 0.084 of the AUC at
     step 1, and 0.076 and 0.082 with the play lengths alone, whose averages are right and
     whose narrow spread is left to tell. With the spread, by 0.043 and 0.058. What gives the
     games away is penalties (12.0 and 12.1 a game against 13.2; gap 4), yards a play, timeouts
     in the last two minutes and the margin.
   - **The walk-forward**, as at steps 1 and 2 (`ffsim walkforward --seasons Y --engines
     scrimmage`, each season of 2023–26, 3,000 simulations a week), on the 68 weeks both
     played. 2026's week 15, this weekend's, ran too and is left out, as at step 2: the data
     has no scores for it yet, so no players' or defences' points.

     | The walk-forward, 2023–26 | Step 3 | Step 2 |
     |-|-:|-:|
     | Players: CRPS | 3.328 | 3.328 |
     | – below the 10th percentile | 8.7% | 8.7% |
     | – above the 90th | 11.0% | 11.0% |
     | – above the 99th | 1.31% | 1.31% |
     | Quarterbacks: below the 10th | 11.6% | 11.4% |
     | – above the 90th | 12.5% | 12.4% |
     | Pairs: from real, on average | 0.022 | 0.021 |
     | – more than 2 se off | 3 | 3 |
     | Stacks: CRPS | 10.186 | 10.186 |
     | – below the 10th percentile | 9.1% | 9.0% |
     | – above the 90th | 12.2% | 12.3% |
     | – above the 99th | 1.76% | 1.76% |
     | – with a bring-back: above the 90th | 11.4% | 11.4% |
     | Moneyline: Brier score | 0.211 | 0.211 |

     - Nothing moves beyond noise: the quarterbacks' shares by 3 and 2 of their 1,978 games,
       the pairs 0.0215 from real at both. The same three pairs miss: the quarterback with his
       second wide receiver (+0.276; real +0.325 ± 0.041) and with his defence (−0.048; real
       −0.100 ± 0.045), and the first wide receiver with the other side's defence (−0.117;
       real −0.168 ± 0.044).
     - With fewer plays simulated teams score a little less: 0.05 under their lines at home
       and 0.01 under away (step 2 0.03 under and 0.04 over).
   - **Tests.** The tests that read the engine's clock measure it with `play_duration`, so they
     hold with the new lengths. One, of how offences one score behind keep snapping in the
     fourth quarter (phase 2 step 15), reckons where each play ended from its average seconds,
     2 inside the rule's 10. With the long tail, 2 of its 878 plays took longer than that and
     left less than 10 seconds, so in that test each play takes its average
     (`DURATION_LOG_SD` 0). The full suite passes (311 tests).
4. **The weakest offences.** Moved to phase 9, and done there (its step 5). An edge is clipped
   at ±0.95, so the engine can't hold a team much below 16 points: teams whose lines imply 16
   or fewer score 1.5 points over them in replays (real ones 0.2 under, ± 0.7), and the
   defences facing them score less than real ones for it (gap 5). The options, from gap 5: a
   strength that shows in more of how plays turn out, so that a unit of edge is worth more; or
   a third play drawn for edges beyond the clip.
5. **The verdict again.** Moved to phase 9, and done there (its step 7): the default
   simulator left the usual run. With steps 2 to 4 in, the walk-forward on ETR's weeks (10 to
   the last played) and the contest replays are played again with the new engine, and phase
   7's rule (`ffsim verdict`) says whether the usual run changes. If it does,
   `WEEK_ENGINES["usual"]` changes with it.

Phase 8 stops at step 3: on 21 December the work so far was read back against the goal, and
what gives games away comes first (phase 9).

### Phase 9: the gaps that give games away (done)

From phase 3 on, Scrimmage was judged more and more by lineups:
- A miss got a step of its own only if it clearly changed players' DraftKings points (phases
  3 and 4), and the known gaps were put off for not moving points ("it moves flags, not
  scoring", gap 4).
- Phase 7's rule, which put Scrimmage in the usual weekly run, scores lineups only, and phase
  8 kept `check` as a guard.
- On slates, each player's points are scaled to their projection after the games are played
  (gap 13), so the slate measures can't see the plays.

Meanwhile `check` has read about 0.60 for games, 0.57 for drives and 0.60 for plays since
phase 2 step 14, and what gives the games away has stayed the same: plays, penalties,
timeouts late in a half, a play's seconds, yards a play. This phase goes back to the goal:
games that can't be told from real ones, and slates whose points are their games'.

What's there already:
- `check` fits on 2021–26, the 2025–26 seasons it replays included, and takes each team's
  habits from the season it replays: about 30% of the plays it draws from are the test
  seasons' own, and the habits know how the season went. `teams` and `players` replay each
  half-season with the habits of the other half, but fit on every season too.
- At phase 8 step 3 (seeds 0 and 1):
  - games score 0.588 and 0.601, given away most by penalties (12.0 and 12.1 a game against
    13.2), yards a play, timeouts in the last two minutes and the margin;
  - drives 0.570 and 0.580;
  - plays 0.579 and 0.593, with a play's seconds still giving them away most (by 0.043 and
    0.058).
- The known gaps, biggest first, with three found on 21 December (11 to 13).

Measured with `check` out of sample (step 1), on seeds 0 and 1:
- Each half of each test season (its even or odd weeks) is played by models fitted on every
  other game. Its own season's other half stands in for the newest kickoffs, pace and
  pass-or-run calls, and the teams' habits are measured on that other half, as `teams` and
  `players` replay.
- Its known-gaps report counts kickoffs (onside kicks by quarter and score) and flags too, and
  the play classifier also sees the play before each one in the drive.

`teams`, `players` and `describe` run where a step changes what they measure. The walk-forward
(every week from 2023 on, and ETR's weeks) runs where a step changes slates, and at step 7.

A change goes in if it closes its misses without opening others, and `check`'s classifiers
are no worse than step 1's baseline beyond noise (the spread of the two seeds). A change that
goes in reaches the weekly run's Scrimmage set with it. Lineups don't decide here: phase 7's
rule is taken again at step 7 and says only whether the usual run changes. The phase has
seven steps, fixed now; phase 8's steps 4 and 5 are its steps 5 and 7. What the measure shows
beyond them goes to the known gaps.

1. **The measure.** Done. `check` plays each half of each test season out of sample, its
   known-gaps report counts kickoffs and flags, and the play classifier sees the play before.
   The measure also found three places where the two logs put the same moment differently,
   and both now put them alike. None changes how games play: one seed replayed with the code
   before and after this step gives the same 66,938 events and the same points, and only those
   labels differ. The baseline below, on seeds 0 and 1, is the bar for steps 2 to 6. `teams`,
   `players` and `describe` read nothing this step changed, so they weren't run again.
   - **Out of sample** (`python -m scrimmage check`; `--in-sample` runs it as before).
     - Each half of 2025 and of 2026 (its even or odd weeks) is played by a model fitted on
       every other game of 2021–26, with a QualityMap of its own. The teams' habits come from
       the season's other half, and each head coach's fourth-down and two-point habits from
       all of the coach's other games with the team, as `teams` replays.
     - The four fits and replays take 9 minutes, against 3½ for the one before (about 12 and
       6 minutes in all, on one core).
     - It moves the classifiers less than noise. On seed 0, with the play before seen and the
       logs as before: 0.588, 0.570 and 0.597 in sample (games, drives, plays), and 0.594,
       0.563 and 0.598 out of sample. Seed 1 out of sample: 0.603, 0.571 and 0.603. So the
       fit's sight of the seasons it replays (2025–26 are 30% of 2021–26's games and plays)
       hid little the classifiers can see.
     - It moves scoring: 45.0 and 44.7 points a game out of sample, against 45.7 in sample
       and 46.1 real, and points are among the games' top tells. Played by models that haven't
       seen the season, the strength the lines imply falls short of real scoring (gap 5,
       step 5).
   - **The play before.** The play classifier sees the play before each one in the drive
     (same offence and half, not after a touchdown; flags and timeouts between are passed
     over): its kind (run, completion, other pass, sack, scramble), its yards and whether it
     moved the chains. In sample on seed 0 the classifier read 0.597 with it, against phase 8
     step 3's 0.579 without it; the clock a play started on was its second tell and the play
     before's yards its third. Most of that was two conventions of the engine's log (gap 10)
     that the play before shows up, the clock after a flag and a snap's yards: with both read
     alike, the classifier reads 0.569 and 0.576 with the play before, below the 0.579.
   - **What the two logs now put alike.**
     - **The clock after a flag** (gap 10). The engine logged the snap after a flag as on a
       stopped clock, since its flag has already run the clock to that snap. Real logs read it
       as restarted where the clock ran into the flag and it isn't late in a half
       (`log.clock_after`). The engine now logs that snap, and a timeout before it, by that
       rule, in the whole seconds the log keeps; it still plays the snap on a stopped clock.
       Where no flag came between, a play after a run or a completion already started on the
       same clock as real ones (within 0.2 points of share). Snaps on a restarted clock
       outside the late windows now come 6,772 a replay against 6,791 real, with the same
       seconds to the next snap (median 31, 10th and 90th percentiles 6 and 42 against 6 and
       41), where they came 4,590 with a median of 36. The restart pool's buckets for after a
       flag (`models.fit`) have gone unused since the engine came to run a flag's seconds to
       the next snap: nothing sets the engine's `after_flag`.
     - **A snap's yards** (gap 10). A simulated snap's `yards` runs on through a flag after the
       play. `check`'s game and play features and its gaps report now read a simulated snap's
       own yards (`benchmark.play_yards`), as a real log's `yards` is and as `together` reads
       them. Explosive plays now read 7.02 and 6.87 a game against 7.02 real, where they read
       7.32 and 7.18. On one 2025 log the play classifier read 0.574 on the logged yards and
       0.569 on the plays' own.
     - **Flags.** nflverse leaves offsetting and declined flags on rows that wipe out a snap
       unmarked (96 in 2025–26, 0.20 a game), so the real log didn't count them, while the
       engine, drawing those rows, logged each as a flag. Every such row is now a flag in the
       real log too. A simulated kickoff's or punt's flag carried no yards (1.07 and 0.62 a
       game for neither side, against 0.31 and 0.00 in real games); it now carries its real
       play's.
   - **Kickoffs** (gap 11; real 2025–26 against seeds 0 and 1):

     | A game | Real | Simulated |
     |-|-:|-:|
     | Kickoffs | 10.35 | 10.21 / 10.16 |
     | Onside kicks | 0.190 | 0.194 / 0.157 |
     | – share in the first three quarters | 0 | 0.76 / 0.74 |
     | – share from a side ahead or tied | 0 | 0.77 / 0.79 |
     | – share in the last 5:00 | 0.80 | 0.08 / 0.12 |
     | – share the kicking side kept | 0.088 | 0.113 / 0.113 |
     | Kickoffs in the last 5:00 from a side behind: onside share | 0.49 | 0.02 / 0.003 |

   - **Flags** (gap 4; offsetting and declined ones counted):

     | A game | Real | Simulated |
     |-|-:|-:|
     | Flags | 13.35 | 12.22 / 12.13 |
     | – wiping out a scrimmage snap | 9.20 | 8.65 / 8.67 |
     | – – of those, before the snap | 3.59 | 3.23 / 3.30 |
     | – on a scrimmage play that counts | 1.81 | 1.89 / 1.74 |
     | – on kicks and tries, or wiping one out | 2.33 | 1.68 / 1.72 |
     | – against the offence | 7.46 | 6.92 / 6.83 |
     | – against the defence | 5.32 | 4.72 / 4.72 |
     | In 2025 | 12.93 | 12.17 / 12.20 |
     | In 2026 | 13.89 | 12.28 / 12.05 |
     | The two teams' flags in a game: correlation | 0.18 | −0.01 / 0.05 |
     | Flags against both teams in a game: sd | 4.31 | 3.46 / 3.50 |

     The engine draws its flags from 2021–26 as a whole, so it has as many in 2025 as in
     2026, where real games had 12.9 and 13.9. Nothing ties the two teams' flags in a game
     together, where real games' go together, as an officiating crew's own rate would make
     them (step 3).
   - **The baseline** (seeds 0 and 1):
     - Games 0.586 and 0.594. What gives them away: plays (122.4 and 123.0 a game against
       121.3), points (45.0 and 44.7 against 46.1), timeouts in the last two minutes of a half
       (3.97 against 4.44), snaps in the last two minutes, flags, and yards a play (5.36 and
       5.29 against 5.43).
     - Drives 0.565 and 0.573: first downs, yards, seconds and flags.
     - Plays 0.569 and 0.576: a play's seconds (0.056 and 0.064), well ahead of the field
       position, the time left in the half, the distance and the play before's yards (0.007 to
       0.017 each).
2. **Onside kicks** (gap 11). Done. The kicking side tries an onside kick where real sides do,
   by the score, the time left and its timeouts, and the kick is drawn from the real onside
   kicks or from the others.
   - **What real sides do.** In 2025–26 every onside kick came in the fourth quarter from a
     side behind: none in 3,798 kickoffs before it (795 of them from a side behind), and none
     from a side ahead or tied (none in 2024 either). In the fourth quarter, from behind:
     - down 1 to 8, 0 of 125 kicked onside with more than 5:00 left, 5 of 62 between 5:00
       and 2:00, and 30 of 36 after;
     - down 9 to 16, 4 of 51 with more than 5:00 left and 33 of 33 after;
     - down 17 or more, 14 of 32 with more than 5:00 left, 5 of 11 between 5:00 and 2:00 and
       0 of 8 after;
     - in the last 5:00, down 1 to 16: 27 of 27 with no timeouts left, 14 of 18 with one, 14
       of 29 with two and 13 of 57 with three.
   - **The engine.** A boosted choice (`models.ONSIDE_LEAF`, on `models.onside_frame`: the
     quarter, the time left, the kicking side's lead and both sides' timeouts) is fitted on
     the recent seasons' fourth-quarter kickoffs from a side behind, those the kicks
     themselves come from, and asked only there (`engine.do_kickoffs`). An onside kick is
     one of the real onside kicks, any other kickoff one of the others.
     - Fitted on three of 2025–26's four half-seasons and scored on the fourth (358
       kickoffs, 91 onside), leaves of at least 20 kicks did about as well as any: log loss
       0.207 (best 0.202 with 15), against 0.262 with the decisions' usual 40 and 0.568 for one
       rate for all. Adding 2024's kicks, under other onside rules, didn't help.
     - Fitted on every kickoff from a side behind in regulation instead, the choice gave the
       first three quarters a chance of 0.1% to 0.7% each: 2 of 279 onside kicks in 1,200
       games played by a 2025 fit came there.
     - Fitted on 2025–26, its chances on those kickoffs average their real shares: 0.087
       from behind with 15:00 to 5:00 left (real 0.087) and 0.487 in the last 5:00 (real
       0.487).
   - **Kickoffs** (`check`, real 2025–26 against seeds 0 and 1):

     | A game | Real | Step 1 | Step 2 |
     |-|-:|-:|-:|
     | Kickoffs | 10.35 | 10.21 / 10.16 | 10.07 / 10.15 |
     | Onside kicks | 0.190 | 0.194 / 0.157 | 0.177 / 0.165 |
     | – share in the first three quarters | 0 | 0.76 / 0.74 | 0 / 0 |
     | – share from a side ahead or tied | 0 | 0.77 / 0.79 | 0 / 0 |
     | – share in the last 5:00 | 0.80 | 0.08 / 0.12 | 0.87 / 0.87 |
     | – share the kicking side kept | 0.088 | 0.113 / 0.113 | 0.047 / 0.108 |
     | Kickoffs in the last 5:00 from a side behind: onside share | 0.49 | 0.02 / 0.003 | 0.54 / 0.51 |

   - **What's left: the situations.** The engine has more kickoffs from behind in the last
     minutes than real games, and more of them where real sides nearly always kick onside.
     Played by the 2025–26 fit (2,000 games), it had 0.331 kickoffs a game from behind in
     the last 5:00 against 0.312, 0.086 down 9 to 16 against 0.069. So the choice's chance
     there averages 0.571 against real situations' 0.487, and it kicks 0.183 onside kicks a
     game there against 0.152. With 15:00 to 5:00 left it kicks 0.033 against 0.037, with
     fewer kickoffs from 17 or more behind (0.046 against 0.067). That is how games come to
     the last minutes (gap 2, step 4).
   - **The classifiers.** Games 0.635 and 0.594, drives 0.579 and 0.579, plays 0.572 and
     0.577 (step 1: 0.586 and 0.594, 0.565 and 0.573, 0.569 and 0.576). Seed 0's games moved
     with the random draws, not the onside kicks: with one fit (in sample) and four seeds
     each, games read 0.610 with the choice and 0.612 without it, and drives 0.573 and
     0.574, where one engine's four seeds ran from 0.58 to 0.65 for games. So two seeds
     understate the games classifier's noise; where a step's two seeds disagree, it is
     compared with and without the change on four seeds of one fit. What gives games away is
     much as at step 1: timeouts and snaps in the last two minutes (timeouts 3.94 and 4.06
     against 4.44), plays, flags, the margin and the pass rate. Points: 44.5 and 45.1 (step 1
     45.0 and 44.7, real 46.1).
   - **Tests.** `test_onside_kicks_come_where_real_sides_try_them`. The look read-back
     (`test_team_looks_are_read_back_from_simulated_games`) plays 1,000 games where it played
     600. Its rare 13 personnel read back with an sd of 0.08 over twelve seeds either side of
     this step, up to 0.18 off, and the step's draws took seed 5 to 0.153 against a tolerance
     of 0.15; in 1,000 games every look was within 0.093 over six seeds. And
     `test_quality_changes_how_a_play_ends_only_part_of_the_time` plays each of its offences
     in four lots of 2,400 games where it played one. With shares of 0 a strong offence's
     catches went 0.90 yards farther over twelve seeds of one lot, with an sd of 0.10, so its
     margin of 0.8 failed one seed in six, before this step and after; with four lots, 0.86.
   - Not run: `teams`, `players`, `describe` and the walk-forward. The step takes away the
     0.12 to 0.15 onside kicks a game the engine kicked in the first three quarters and
     kicks about as many in the last minutes. Nothing those measure turns on it beyond
     points, which moved within noise, and step 7 runs the walk-forward.
3. **Penalties** (gap 4). Done. Flags come at each season's own rate, and each game draws a
   factor of its own that all of its drawn flags share, so the two teams' flags in a game go
   together as real ones do. Real crews' rates differ, but too little of a crew's rate lasts
   from one season to the next to play it by crew, so the game's factor stands in for the crew
   and the game together. The engine plays the three kinds of flag it had no pool for: on
   a punt or a field goal it wipes out, before a try, and on a try or a field goal that
   stands. The snap after a flag is played on the clock the real rule gives it.
   - **What real flags do** (2021–26).
     - **Seasons.** No-play flags came on 6.3%, 6.1%, 6.2%, 7.1%, 6.7% and 7.3% of the
       snaps of downs 1 to 4, an sd of 0.075 in the log about their mean.
     - **Teams.** A team's flags a game in one half of a season and in the other correlate
       +0.45 in 2021 and −0.18 to +0.11 since: a team's own rate lasts too little to play.
     - **Crews.** The crew-seasons of 2025–26 had an sd of 9% about their season's rate, net
       of chance (7% over 2021–25). But a referee's rate one season says little of the next
       (correlations of +0.70, −0.25, +0.04 and +0.17 from one season to the next), and games
       with the same crew differ beyond chance too (an sd of 15%). The counts of any two kinds
       of flag in a game have a covariance of about 3% of the product of their means, as one
       factor with an sd of about 18%, shared by all of a game's flags, would give.
     - **Kicks and tries.** Flags in punt or field goal formation wipe out 4.2% of the punts
       and 3.0% of the field goals called on fourth down (nflverse's "other" plays, 0.43 a
       game in 2025–26; the text says which formation). A flag comes before 0.9% of extra
       points and 8.4% of two-point tries (a row with no down), and stands with the kick on
       1.5% of extra points, 2.0% of two-point tries and 0.3% of field goals.
     - **The clock after a flag** (2025–26). Real offences went to the line without a huddle
       after 1.5% of the flags that restarted the clock, against 11% after plays out of bounds.
   - **The engine.**
     - **The season's rate.** `teams.season_flags` reads how much more often (log) flags wiped
       out snaps in the games the teams' habits are measured on than the fit's
       `penalty_rate` (now the recent seasons' rate), shrunk toward 0 by how much real seasons
       differ (`teams.FLAG_SEASON_SD`, 0.07) against the count's own noise. It is a style
       column ("flags") of each team, and a game's level is the exponent of its two teams'
       mean.
     - **The game's factor** (`models.FLAG_GAME_SD`, 0.19). Each game draws a lognormal factor
       that every flag the engine draws shares: on snaps, on kicks and before tries. Real
       flags on plays that count come with the plays drawn, untouched by it. So it is sized by
       replaying 2025–26 (each game four times, fitted in sample) to give the two teams'
       flags in a game the real correlation:

       | The game's factor, sd | 0 | 0.15 | 0.19 | 0.22 | 0.30 | Real |
       |-|-:|-:|-:|-:|-:|-:|
       | The two teams' flags in a game: correlation | 0.00 | 0.135 | 0.180 | 0.214 | 0.336 | 0.179 |
       | Flags in a game: sd | 3.72 | 4.18 | 4.38 | 4.60 | 5.19 | 4.37 |

     - **Kick flags** (`models.fit`'s `kick_flags`). A punt or a field goal called on fourth
       down is wiped out at its kind's real rate times the game's level, by one of the real
       flags of its kind (its yards, first down, whether before the snap, and seconds). It is
       logged as an "other" row with its formation (`kick_formation`).
     - **Flags before a try** (`try_flags`), at each kind's real rate times the level: a
       penalty row with no down, which moves the try by its real one's yards. **Flags that
       stand** (`marks`) are logged on the try or the field goal as its penalty and yards.
       Punts and kickoffs with a flag are drawn at their real share times the level.
     - **The clock** (`engine.wipe_out`). If it was running into the flag and it isn't late in
       the half, as the log will read it, the officials restart it once the flag's own play is
       over (`models.FLAG_PLAY_SECONDS`, 4.8 seconds; none before the snap). The offence's wait
       is drawn from real ones after the same kind of flag: 16.0 seconds from a flag on the
       play to the next snap, 14.1 from one before the snap and 8.3 from one in kick formation,
       huddled (`models.fit`'s restart pool, which no flag reached before this step). Its
       choice of tempo sees the restarted clock, shifted by `flag_hurry` (−1.46 in log-odds,
       fitted on those flags): played as a restart after a play out of bounds, offences hurried
       after 8% of them, 0.37 a game against 0.06, and now 0.11. A flag's play that passes the
       two-minute warning leaves the clock stopped. Otherwise the clock stays stopped, and the
       flag's real seconds to the next snap run at once. A flag in kick formation after the
       kick leaves the clock stopped, as the kick does (`log.clock_after` now reads real logs
       so too).
     - **The text.** A flag in kick formation reads as a real one: "(Punt formation) PENALTY on
       KC-#P, False Start, 5 yards, enforced at KC 36 - No Play.", or the kick and then
       "NULLIFIED by Penalty". A flag before a try reads as a real one before the same kind of
       try, each kind from its own real rows (half the distance from the 2 is a yard, not seven
       and a half). A try or a field goal whose flag stands reads as a real one with a flag
       enforced for the same yards, and one without a flag as a real one without.
   - **Flags** (`check`, real 2025–26 against seeds 0 and 1; a flag before a try now counts
     with kicks and tries, not with flags that wipe out a snap, which takes 0.08 a game from
     the real snaps' count that step 1 gave):

     | A game | Real | Step 1 | Step 3 |
     |-|-:|-:|-:|
     | Flags | 13.35 | 12.22 / 12.13 | 13.22 / 13.54 |
     | – wiping out a scrimmage snap | 9.13 | 8.65 / 8.67 | 9.17 / 9.39 |
     | – – of those, before the snap | 3.53 | 3.23 / 3.30 | 3.50 / 3.50 |
     | – on a scrimmage play that counts | 1.81 | 1.89 / 1.74 | 1.75 / 1.74 |
     | – on kicks and tries, or wiping one out | 2.41 | 1.68 / 1.72 | 2.30 / 2.41 |
     | – – of those, wiping out a punt or a field goal | 0.435 | 0 / 0 | 0.415 / 0.472 |
     | – – of those, before a try | 0.079 | 0 / 0 | 0.080 / 0.072 |
     | – against the offence | 7.46 | 6.92 / 6.83 | 7.60 / 7.52 |
     | – against the defence | 5.32 | 4.72 / 4.72 | 5.04 / 5.42 |
     | In 2025 | 12.93 | 12.17 / 12.20 | 13.10 / 13.10 |
     | In 2026 | 13.89 | 12.28 / 12.05 | 13.39 / 14.12 |
     | The two teams' flags in a game: correlation | 0.18 | −0.01 / 0.05 | 0.19 / 0.13 |
     | Flags against both teams in a game: sd | 4.31 | 3.46 / 3.50 | 4.24 / 4.21 |

     Flags fell out of what gives games away: a game's flags are 0.03 sd under and 0.05 over
     real, with their spread (an sd of 4.36 and 4.35 against 4.37), where step 2's were 0.34
     and 0.33 under with an sd of 3.5. A drive's flags: 0.552 and 0.564 against 0.558 (step 2
     0.515 and 0.513).
   - **Plays and points.** 121.8 and 122.2 plays a game against 121.3 (step 2 122.6 and 122.6),
     and 121.3 and 121.4 rush and pass plays in regulation against 120.5 (step 2 121.6 and
     121.6). Flags now take as much of the clock as real ones: replayed in sample (each game
     four times), 9.51 flags take 108.5 seconds of regulation a game against 9.64 and 105.3
     real, where the engine's 8.61 took 95.0, and the plays 3,264 seconds against 3,269
     (3,280 before the step). Points 45.0 and 45.2 against 46.1 (step 2 44.5 and 45.1).
   - **The classifiers.** Games 0.610 and 0.569, drives 0.578 and 0.561, plays 0.574 and
     0.576 (step 1: 0.586 and 0.594, 0.565 and 0.573, 0.569 and 0.576). The two seeds part
     (seed 0's games up from step 1, seed 1's down), so the step was compared with and
     without it, on one fit each (in sample) and four seeds: games read 0.567 with it (0.550
     to 0.581) and 0.610 without it (0.583 to 0.648), drives 0.572 and 0.573. What gives games
     away now: plays, yards a play, the pass rate, punts, and timeouts and snaps in the last
     two minutes. Drives: first downs (1.95 and 1.97
     against 1.83; step 2 1.94 and 1.93), yards and seconds. Plays: a play's seconds (0.056
     and 0.056), then the play before's yards, the yard line and the time left.
   - **What's left** (gap 4).
     - Flags on plays that count (1.8 a game) come with the drawn plays, untouched by the
       season's rate and the game's factor.
     - Real games with more flags have more snaps (a correlation of 0.165 over 2025–26), the
       engine's don't (0.002, and 0.077 with no game factor). What ties them in real games
       isn't measured.
     - The waits after a flag that restarted the clock run long: 16.4 seconds after a flag on
       the play against 15.6, 14.6 before the snap against 13.7 (the teams' pace offsets
       lengthen them; the waits after a play out of bounds match, 35.5 seconds against 35.5).
     - Flags in field goal formation come only on fourth down, so a field goal tried on an
       earlier down, late in a half, has none.
     - A defence's flag on a good extra point the offence takes as a new try (0.02 a game:
       "1 yard, enforced at the 15 - No Play", and the try again) is played as a flag that
       stands; its text has a real flag enforced between downs, for 15 yards where the log
       has 1.
   - **Tests.** `test_flags_follow_the_season`, `test_flags_in_kick_formation`,
     `test_flags_before_tries`, `test_each_game_has_its_own_flags` and
     `test_offences_seldom_hurry_after_a_flag` (new). `test_clock_rules` has a flag in kick
     formation. The clock after a flag (`test_the_clock_after_a_flag_is_logged_by_the_real_logs_rule`)
     takes "other" rows too, and `test_quarter_ends` no longer leaves out a snap after a flag:
     with no chance of snapping again, a restarted clock is let run out after a flag too.
     The full suite passes (321 tests).
   - **The text** (`describe`, seed 0, fitted in sample; before this step and with it). The
     text classifier (B) reads flags 0.552 and 0.558, kicks and tries 0.527 and 0.543, and
     whole drives 0.579 and 0.566; with names taken out, 0.543 and 0.541, 0.532 and 0.537,
     and 0.571 and 0.554. Before the step "(Kick formation)" and "(Punt formation) PENALTY"
     were among what gave flags and drives away most, and now they aren't: of the simulated
     flags that wipe out a play, 0.41% read "(Kick formation)", 2.17% "(Punt formation)" and
     0.58% "(Field Goal formation)", against 0.39%, 2.39% and 0.56% of 2025–26's (none in
     kick formation before). Sacks and scrambles (0.551 and 0.572) and punts with names taken
     out (0.516 and 0.536) moved most, by the names and clock readings of single real plays:
     other games were drawn. The files still read back as their logs: `kick_formation` in
     every cell, the clock before the snap in 99.93% of cells (99.92% before the step), and
     `pre_snap` but for 9 flags (8 before).
   - **Team habits** (`teams`, seed 0, before this step and with it) moved within noise: the
     no-huddle share 0.084 and 0.082 (real 0.087), seconds between huddled snaps 34.19 and
     34.21 (real 33.99), and the two teams' first downs in a game correlate −0.187 and −0.220
     (real −0.152 ± 0.027).
   - Not run: `players`, whose shares and points the step leaves alone beyond plays a game,
     and the walk-forward, which step 7 runs.
4. **The last minutes, and plays a game** (gaps 1 and 2). Done. Defences call their late
   timeouts at the recent seasons' rate, and a defence lets a kneel-down run out the clock only
   when it is more than 16 points down (the rule that waited on gap 1). Each season waits its
   own seconds before a snap and goes for it on fourth down at its own rate. The measure turned
   up two misses in flags: a flag's first down came from the next snap's down, and every down
   drew flags at one rate. Now a flag gives a first down only where a real one of its kind would,
   and comes at its own down and distance's rate. A kickoff is now a touchback only where the
   real kick drawn was one, and the two-minute warning comes at 2:00 as the log reads the clock.
   2026 now runs as many plays as real games, but 2025 still runs about two a game over. The
   cause is its drives, not its pace (What's left).
   - **What real games do.**
     - **Late timeouts** (with the clock running and a timeout in hand, per chance). Real
       defences have called more of them lately. In the fourth quarter's last two minutes they
       called on 26.5% of their chances in 2021–24 and 32.4% in 2025–26, in the first half's last
       two minutes 20.7% and 24.4%, and from 5:00 to 2:01 22.4% and 22.0%. The defence's
       timeout trees, fitted on all of 2021–26, give 2025–26's chances 28.8%, 22.8% and 22.3%
       (real 33.0%, 26.0% and 22.6% on the fit's own chances).
     - **Down two scores.** In the last two minutes a real defence 9 to 16 points down calls one
       on 47.8% of its chances (2021–24) and 66.0% (2025–26), one 17 or more down on 5.7% and
       1.4%. The engine's kneel rule had any defence more than 8 down concede, so one 9 to 16
       down called on 9.1% of its chances (step 3, seed 0).
     - **Seasons' paces.** At normal tempo with the clock running, real offences waited 34.36
       seconds huddled in 2025 and 34.03 in 2026, and 26.13 and 23.63 without a huddle. The
       engine drew both seasons' waits from one pool: 25.2 to 26.0 seconds without a huddle in
       each (step 3). Against the fit's recent pool, 2025's offences waited 0.15 seconds longer
       huddled and 0.88 longer without a huddle, and went for it on fourth down +0.23 in
       log-odds more often than the model has it. 2026's waited 0.23 and 1.65 seconds less, and
       went for it −0.03 (2021–26 fitted).
     - **Flags by down** (2021–26). Flags wiped out 5.7%, 6.0%, 8.6% and 14.3% of the snaps of
       each down. On third down 46% of them helped the offence and 33% gave a first down
       whatever their yards, against 33–36% and 22–25% on first and second down. Drawn at one
       rate, the engine had 7.1–7.4% on every down: 1.8 third-down flags a game against 2.4.
     - **A flag's first down.** nflverse counts a first down after 1,134 of the 5,083 flags that
       wiped out a first-down snap (2021–26). The fit read it off the next snap's down instead,
       which is a first down after 5,069 of them: a false start on 1st and 10 began a new series
       five yards back, where real ones leave 1st and 15. The engine's flags gave 5.2 first
       downs a game against 2.6.
     - **Kickoffs that ran no time.** 453 of 15,953 real kickoffs (2021–26) ran no time and were
       not touchbacks: onside kicks the kicking side touched first, kicks out of bounds and
       flags. The engine called every kick that ran no time a touchback.
   - **The engine.**
     - **Late timeouts** (`models.TIMEOUT_WINDOWS`). The defence's timeout trees get a shift in
       log-odds in each of the first half's last two minutes, the fourth quarter's 5:00 to 2:01
       and its last two minutes. It is fitted on the recent seasons' chances there and shrunk
       toward 0 by a prior sd of 0.5 (`timeout_def_shift`, `models.group_shifts`): +0.14, +0.04
       and +0.21 on 2021–26.
     - **The concede rule** (`engine.CONCEDE`, 16). A defence more than 16 points down lets a
       leader's kneel-down run, and the leader kneels without counting its timeouts. A defence
       closer than that plays its timeouts as the trees have it (before the step, 8 points).
     - **Each season's pace** (`teams.season_pace`, `season_go`). Each wait before a snap at
       normal tempo in a season's games is read against the mean of the engine's pool it would
       be drawn from (by score group, huddled or not), and each fourth down outside the late
       windows against the model's chance with the team's habit. Each is shrunk toward 0 by how
       much real seasons differ: 0.24 seconds huddled, 1.0 without a huddle and 0.16 in
       log-odds (`SEASON_PACE_SD`, `SEASON_HURRY_PACE_SD`, `SEASON_GO_SD`). `team_style` adds
       them to every team's paces and fourth-down habit, as it adds the season's flags.
     - **Flags by down and distance** (`models.flag_rate`, `flag_bucket`). Each of 16 cells
       (down, and 3 yards or less to go, 4 to 6, 7 to 10, or more) has its own rate, from every
       season and at the recent seasons' level. On 2021–26: 5.6% to 7.8% on first and second
       down, 7.3% to 10.4% on third and 13.2% to 20.5% on fourth. The flag drawn comes from a
       pool of 32 buckets (whether the clock ran into it, late in a half or not, its down, and
       3 yards or less to go or not), and a thin bucket borrows the nearest full one's flags
       (`build_pool`'s `nearest`). `teams.season_flags` reads a season's rate against the
       snaps' own downs and distances.
     - **A flag's first down** (`models.flag_first`, realdata's `auto_first`). A flag gives a
       first down if the real one drawn gave one by its kind, or if its yards reach the line to
       gain. A kind gives one when it is a foul on the defence other than offside, encroachment,
       a neutral zone infraction, delay of game, too many men, illegal substitution, running
       into the kicker or an illegal formation (`realdata.NO_FIRST_DOWN`), and nflverse counted
       the first down. Otherwise the flag leaves the down to play again, the yards to go less
       what it moved the ball.
     - **Kickoffs** (`models.fit`'s `kickoffs`) keep the real kick's touchback, and a kick's
       text says "Touchback" only where the log does.
     - **The two-minute warning** (`engine.reaches_two_minutes`) comes when the clock reaches
       2:00 in the whole seconds the log keeps. On its exact clock the engine could snap with
       120.4 seconds left and the clock running, which the log reads as a running clock at 2:00:
       0.05 such snaps a game at step 3, where real 2025–26 games had 1 in 480. The step 3 test
       of the clock after a flag found it, on one flag of 2,633 whose restarted clock ran into
       that second before the snap. On 4,000 games of the in-sample fit the fix takes those
       snaps to none and leaves the late timeouts as they were (31.2% of the chances in the
       fourth quarter's last two minutes, against 30.1% without it).
   - **Flags by down** (`check`, real 2025–26 against seeds 0 and 1):

     | A game | Real | Step 3 (seed 0) | Step 4 |
     |-|-:|-:|-:|
     | Flags on first down | 3.29 | 4.07 | 3.34 / 3.44 |
     | – of them, a first down | 24.3% | 58.2% | 22.6% / 23.1% |
     | Flags on second down | 2.76 | 3.02 | 2.73 / 2.68 |
     | – of them, a first down | 26.9% | 54.9% | 28.1% / 29.1% |
     | Flags on third down | 2.45 | 1.83 | 2.48 / 2.45 |
     | – of them, a first down | 36.9% | 57.0% | 39.6% / 38.9% |
     | Flags on fourth down | 0.60 | 0.22 | 0.58 / 0.59 |
     | – of them, a first down | 25.5% | 58.7% | 26.8% / 25.3% |
     | First downs by a flag | 2.60 | 5.19 | 2.66 / 2.68 |

   - **Late in halves** (a defence's timeouts per chance, with the clock running and a timeout
     in hand):

     | A defence's timeouts | Real 2021–24 | Real 2025–26 | Step 3 (seed 0) | Step 4 |
     |-|-:|-:|-:|-:|
     | Fourth quarter, last 2:00 | 26.5% | 32.4% | 26.0% | 26.1% / 28.5% |
     | – down 9 to 16 | 47.8% | 66.0% | 9.1% | 77.7% / 76.4% |
     | – down 17 or more | 5.7% | 1.4% | 2.8% | 4.5% / 4.7% |
     | – tied | 39.1% | 53.0% | 43.6% | 42.6% / 42.7% |
     | Fourth quarter, 5:00 to 2:01 | 22.4% | 22.0% | 26.0% | 26.5% / 27.0% |
     | First half, last 2:00 | 20.7% | 24.4% | 23.5% | 23.9% / 24.9% |
     | Calls a game, fourth quarter's last 2:00 | 0.68 | 0.83 | 0.65 | 0.67 / 0.71 |

     Timeouts in the last two minutes of each half: 4.24 and 4.38 a game against 4.44 (step 3
     4.08 and 4.08). Over a seed's 960 games such a rate moves by about 2 points by chance, so
     the fourth quarter's last two minutes read nearer step 3 in seed 0 than they are. On 4,000
     games of each step's own fit on all of 2021–26 (no lines), the rate there went from 25.6% at
     step 3 to 31.2% (0.64 to 0.78 calls a game; real 32.4% and 0.83), down 9 to 16 from 10.3% to
     76.2%, and the halves' last two minutes from 4.07 timeouts a game to 4.38. Down 9 to 16 the
     engine now calls more often than 2025–26's defences, 1.7 standard errors of the real rate
     above it: real ones had 53 such chances in all (0.11 a game; the engine 0.12 and 0.12).
   - **Each season** (seeds 0 and 1; step 3's in brackets):

     | | 2025 real | 2025 | 2026 real | 2026 |
     |-|-:|-:|-:|-:|
     | Seconds before a huddled snap | 34.36 | 34.22 / 34.33 (34.06 / 34.13) | 34.03 | 33.99 / 33.91 (34.25 / 34.13) |
     | – without a huddle | 26.13 | 26.39 / 26.33 (25.18 / 25.49) | 23.63 | 24.47 / 23.78 (25.97 / 25.57) |
     | Rush and pass plays in regulation | 119.94 | 121.73 / 121.72 (122.34 / 121.84) | 121.23 | 120.71 / 121.42 (119.96 / 120.80) |
     | Drives | 20.60 | 21.54 / 21.69 (21.38 / 21.26) | 21.42 | 21.50 / 21.97 (20.81 / 20.91) |
     | Fourth-down tries | 3.21 | 3.25 / 3.06 (3.09 / 3.11) | 2.81 | 2.93 / 2.92 (2.99 / 3.03) |
     | Series from 1st and 10 kept alive | 70.0% | 68.9% / 68.8% | 69.3% | 68.7% / 68.1% |

   - **Plays and drives.** 122.21 and 122.47 plays a game against 121.32 (step 3 121.84 and
     122.21), and 121.3 and 121.6 rush and pass plays in regulation against 120.5 (121.3 and
     121.4). 21.52 and 21.81 drives against 20.96 (21.13 and 21.11), 4.58 and 4.73
     three-and-outs against 4.26 (4.22 and 4.11), and 7.86 and 8.04 punts against 7.28 (7.39 and
     7.40). First downs came to 38.2 and 38.2 a game against 38.4 (41.2 and 41.7), 1.77 and 1.75
     a drive against 1.83 (1.95 and 1.97). The flags' false first downs had kept the engine's
     series alive: 71.2% of its series from 1st and 10 ended in a first down or a touchdown
     (seed 0) against 69.7% of 2025–26's. With flags as real ones, 68.8% and 68.5% do, so each
     drive is shorter (5.77 and 5.70 plays against 5.88) and more of them fit in a game. The
     misses are on third down (38.4% and 38.1% of plays convert against 39.8%, from 7.14 and
     7.17 yards to go against 6.97; on 3rd and 11 to 15, 18% and 18% against 20%, and 8% and 8%
     against 10% from 16 or more) and on fourth (50.6% and 51.1% against 54.7%, from 4.1 and
     4.1 yards to go against 3.8). Points 44.4 and 44.2 against 46.1 (step 3 45.0 and 45.2), and
     fourth-down tries 3.13 and 3.03 against 3.07 (3.05 and 3.10).
   - **At real scoring.** The same check, with every line's total 1.27 points higher (2025–26's
     lines total 44.85 a game against 46.12 points), gave points of 45.10 and 46.77. It
     gave 21.62 and 21.44 drives, 7.76 and 7.60 punts, 4.58 and 4.45 three-and-outs, and series
     kept alive 69.2% and 69.9% of the time. The classifiers read games 0.569 and 0.550, drives
     0.514 and 0.522 and plays 0.566 and 0.572. So the scoring level (step 5) takes about a
     fifth of the extra drives (21.53 a game against 21.67, of 0.71 too many), and the rest is
     in how series end.
   - **The classifiers.** Games 0.544 and 0.580, drives 0.524 and 0.509, plays 0.564 and 0.572
     (step 3: 0.610 and 0.569, 0.578 and 0.561, 0.574 and 0.576; step 1: 0.586 and 0.594, 0.565
     and 0.573, 0.569 and 0.576). Drives and punts moved away from real (above), but every level
     reads nearer real than at step 1 in both seeds, and nearer than at step 3 on the two seeds'
     mean (games 0.562 against 0.590, drives 0.517 against 0.570, plays 0.568 against 0.575).
     Seed 1's games read 0.580 against step 3's 0.569, inside the 0.036 that this step's two
     seeds differ by. So the step goes in. What gives games away now: plays, flags, punts and
     drives, and (seed 1) snaps in the fourth quarter's last two minutes and field goal tries.
     Drives: points, seconds, the score and the time left in the half when they start. Plays: a
     play's seconds (0.061 and 0.066), then the yard line, the time left in the half and yards.
   - **What's left** (into gaps 1 and 2).
     - The engine's series are kept alive a point less often than real ones (68.7% against
       69.7%), at third down and at fourth (above), so it has 0.7 drives a game too many and 1.0
       plays. At real scoring, 0.57 drives.
     - 2025 runs 1.8 rush and pass plays a game over in both seeds, and its pace is not the
       cause. Its drives are: 21.6 against 20.6, where 2026's are 21.7 against 21.4. Real 2025
       offences kept series alive more often than 2026's (70.0% against 69.3%) and had 0.8 fewer
       drives a game with as many first downs (38.3 and 38.6). They had fewer punts (7.0 against
       7.4) and fewer drives ending in a giveaway (2.0 against 2.2), and went for it more often
       (3.2 tries a game against 2.8). The engine draws both seasons' plays from one pool, so its
       seasons keep series alive alike (68.1% to 68.9%), though its 2025 offences go for it as
       real ones did (3.25 and 3.06 times a game against 3.21, from `season_go`).
     - From 5:00 to 2:01 of the fourth quarter defences call 1.15 and 1.17 timeouts a game
       against 0.92, as before the step (1.15). With the clock running, a defence 17 or more
       down calls on 22% and 30% of its chances there (real 13%), and one with one timeout left
       on 48% and 48% (real 37%), as at step 3.
     - In the last two minutes, defences tied or up 1 to 8 call fewer than 2025–26's (tied 43%
       of their chances against 53%, up 1 to 8 18% and 19% against 26%; on 4,000 games of the
       in-sample fit 45% and 22%).
   - **Tests.** `test_a_flag_gives_a_first_down_by_its_kind_or_its_yards`,
     `test_flags_come_by_down_and_distance`, `test_defences_call_late_timeouts_at_the_recent_rate`,
     `test_a_defence_three_scores_down_lets_the_clock_run`, `test_each_season_plays_at_its_own_pace`
     and `test_kickoffs_are_touchbacks_as_their_real_plays_were` (new).
     `test_flags_follow_the_season` checks the rate against the snaps' own downs and distances.
     It now plays 1,600 games, where it played 400: at 400 its ratio of flags in kick formation
     to the rest spread with an sd of 0.19 over seeds (1.20 to 1.76 over eight), against a bar
     of 1.2 to 1.9. The full suite passes (327 tests).
   - **The text** (`describe`, seed 0, fitted in sample; step 3's in brackets). The text
     classifier (B) reads sacks and scrambles 0.562 (0.572), punts 0.550 (0.556), kicks and
     tries 0.540 (0.543) and runs 0.578 (0.579), and flags 0.559 (0.558), passes 0.537 (0.533),
     timeouts 0.542 (0.533), kickoffs 0.554 (0.537) and whole drives 0.574 (0.566). With names
     taken out, kicks and tries read 0.546 (0.537), punts 0.523 (0.536), kickoffs 0.497 (0.500)
     and whole drives 0.559 (0.554). What gives single kinds away is still names and the clock
     readings of single real plays, which move with the games drawn. 18.1% of simulated
     kickoffs read "Touchback" (18.4%, real 18.7%), and the log's touchbacks are now real ones'
     share: 18.7% and 19.4% of kickoffs (`check`, seeds 0 and 1) against 18.7%, where step 3's
     were 22.1% and 21.2%. The files still read back as their logs: `touchback` in every cell,
     `kick_formation` in all but one, the clock before the snap in 99.99% of cells (99.93%) and
     `pre_snap` but for 7 flags (9).
   - **Team habits** (`teams`, seed 0; step 3's in brackets). Seconds between huddled snaps
     33.98 (34.21, real 33.99) and without a huddle 25.02 (25.46, real 24.97): each season's own
     pace. The no-huddle share 0.082 (0.082, real 0.087). Plays a drive moved away, 6.03 (6.16,
     real 6.20), as series are kept alive less often (above). The two teams' first downs in a
     game correlate −0.199 (−0.220, real −0.152 ± 0.027) and their plays −0.530 (−0.505, real
     −0.469 ± 0.021).
   - Not run: `players`, whose shares and points the step leaves alone beyond plays a game,
     and the walk-forward, which step 7 runs.
5. **Strength from real scoring** (gap 5; phase 8 step 4). Done. The QualityMap now plays every
   line at real scoring's level. It aims each side at its line plus how far the fit's two
   latest seasons' real teams scored over theirs (`models.line_level`; +0.63 points a side on
   2025–26). The line sets which team is the stronger and by how much, and real scoring the
   level. So offences play at real completion, yards-a-pass and interception rates. An edge now
   goes to ±1.95, where it stopped at ±0.95: beyond 1, a third play is drawn and weighed against
   the one kept. Against an average offence the engine can now hold a team to about 11 points or
   take it to 34, where it could not go below about 17.6 or above 28.5. Teams whose lines imply
   16 points or fewer now score about what they imply.
   - **What real games do.**
     - **The level.** Real teams scored 0.63 points a side over their lines' implied points in
       2025–26 (0.57 in 2025, 0.72 in 2026), 0.51 over in 2023–24 and 0.21 under in 2021–22.
       Over 2016–26 the miss hardly moves with the line: 0.03 ± 0.03 points for each point of
       line (0.12 ± 0.07 in 2025–26). So the lines tell teams apart about right, and their level
       is what moves from season to season. The engine played each line at its own level. At
       step 4 its sides scored 0.25 and 0.32 under their lines in `check` (seeds 0 and 1), 44.4
       and 44.2 points a game against 46.1. They passed for 7.00 and 6.97 yards a pass against
       7.12, and threw a touchdown on 4.3% and 4.4% of passes against 4.7%.
     - **The reach.** An edge kept the better (or worse) of two plays, so at ±0.95 the engine
       could not hold a team much below 17.6 points against an average offence, nor take it
       above 28.5. The map asked for more than the engine could play. Aimed at lines of 12, 14
       and 16 points against 22.4, its sides scored 5.9, 3.8 and 1.6 over them, and at 31 and 34
       2.5 and 5.6 under. Replaying every 2021–26 game (two replays, at the lines' own level):
       - the 172 sides whose lines implied 16 or fewer scored 0.90 over them (real 0.16 under
         ± 0.65);
       - the 181 at 28 to 31, 1.15 over (real 0.04 under ± 0.71);
       - the 22 above 31, 1.83 under (real 0.49 under ± 2.11).
   - **The engine.**
     - **The level** (`models.line_level`, `GameModel.line_level`). The fit's recent seasons'
       real points a side (touchdowns, field goals, tries and the defence's scores) over each
       side's implied points, from the `implied` column that `teams.with_line_offsets` now adds.
       The QualityMap aims each side at its line plus the level. A model fitted on a log without
       lines has 0, the lines' own level. Each season's fit takes its own level, so the
       walk-forward's 2023 slates play at 2021–22's (−0.21) and its 2026 slates at 2024–25's
       (+0.65).
     - **The reach** (`engine.QUALITY_MAX`, 1.95). Up to 1 either way, an edge is the chance of
       keeping the better (or worse) of two plays, as before. Beyond 1, a third play of the same
       look and ending is drawn and weighed against the one kept, with the chance of what is
       beyond 1. The same rules hold for it:
       - a play that ends differently replaces the kept one only part of the time (0.3 for a
         completion, 0.2 for a turnover, 0.4 for keeping the series on schedule);
       - an offence that needs the clock stopped takes it only where both plays leave the clock
         alike.

       Runs, the day's form and the late situations' part of the edge are held to ±1.95 too.
     - **What a unit of edge is worth.** Against an average offence (4,000 games each; the fit on
       all of 2021–26; the league's habits):

       | The edge | −1.95 | −1 | 0 | +1 | +1.95 |
       |-|-:|-:|-:|-:|-:|
       | Points | 11.4 | 16.0 | 22.9 | 29.9 | 34.3 |
       | Completions | 56.1% | 59.7% | 64.5% | 69.7% | 73.5% |
       | Yards a pass | 4.81 | 5.76 | 7.18 | 8.55 | 9.48 |
       | Interceptions a pass | 3.1% | 2.7% | 2.3% | 1.9% | 1.5% |

       So a unit is worth about 7 points up to 1 either way, and about 4.7 beyond.
     - **The map** (`teams.QualityMap`).
       - Its curve has cubic terms in both edges (`POWERS`): its own cubed, the opponent's
         cubed, its own squared times the opponent's, and its own times the opponent's squared.
       - A quarter of its league's offences have edges drawn over all of ±1.95 (`WIDE_SHARE`).
         The rest are drawn over ±0.8, as before.
       - Both sides' edges are solved for together by Newton's method, from the linear solve.
       - Aimed at lines against 22.4 with the league's habits, it comes within 0.7 of every line
         from 12 to 34 points (12: 0.49 over; 16: 0.69 under; 22.4: 0.13 under; 31: 0.20 over;
         34: 0.15 under). Game plans' pairs of lines come within 0.5.
       - Without the cubic terms the curve missed the ends by 1.1 and 0.9. Quartic terms,
         hinges at ±1 or terms in the edge's size fitted held-out games no better (an rms miss
         of 9.14 points for each).
   - **Points against the lines, a side** (`check`, real 2025–26 against seeds 0 and 1):

     | | Real | Step 4 | Step 5 |
     |-|-:|-:|-:|
     | All | +0.63 | −0.25 / −0.32 | +0.48 / +0.76 |
     | 2025 | +0.57 | −0.15 / −0.22 | +0.35 / +0.78 |
     | 2026 | +0.72 | −0.38 / −0.45 | +0.64 / +0.73 |
     | Lines of 16 or fewer (56 sides) | −1.23 ± 1.19 | +0.12 / +0.63 | −0.45 / −0.10 |
     | Lines of 28 to 31 (60 sides) | +1.38 ± 1.11 | −1.40 / −0.14 | −0.44 / 0.00 |

     Replaying every 2021–26 game in sample (two replays at the lines' own level, two seeds of
     the map; step 4's in brackets; real 2021–26 sides with their standard errors):
     - the sides at 16 or fewer scored 0.07 and 0.47 over (0.90 over; real 0.16 under ± 0.65);
     - those at 28 to 31, 0.59 and 0.10 over (1.15 over; real 0.04 under ± 0.71);
     - those above 31, 0.35 and 0.33 under (1.83 under; real 0.49 under ± 2.11);
     - all sides together, 0.02 and 0.15 under (0.00).
   - **How offences pass** (`check`):

     | | Real | Step 4 | Step 5 |
     |-|-:|-:|-:|
     | Completions | 64.4% | 64.3% / 64.0% | 64.8% / 64.7% |
     | Yards a pass | 7.12 | 7.00 / 6.97 | 7.14 / 7.22 |
     | Interceptions a pass | 2.24% | 2.25% / 2.40% | 2.35% / 2.34% |
     | Touchdowns a pass | 4.66% | 4.31% / 4.38% | 4.77% / 4.67% |
     | Yards a pass, lines of 16 or fewer | 5.80 | 5.86 / 5.96 | 5.82 / 5.72 |
     | – 20 to 24.5 | 7.15 | 6.99 / 6.92 | 7.21 / 7.20 |
     | – over 28 | 8.31 | 7.85 / 8.19 | 8.31 / 8.32 |
     | Completions, lines over 28 | 69.6% | 66.9% / 67.3% | 68.5% / 67.9% |

     Sacks came on 6.35% and 6.34% of dropbacks against 6.53%. Runs gained 4.26 and 4.28 yards
     against 4.19, and fumbles were lost on 0.76% of plays in both seeds against 0.69%.
   - **Games** (`check`, seeds 0 and 1; step 4's in brackets).
     - Points 45.8 and 46.4 a game against 46.1 (44.4 and 44.2). Touchdowns 4.84 and 4.85
       against 4.76 (4.59 and 4.55), field goal tries 3.74 and 3.90 against 4.10 (3.87 and
       3.91), and yards a play 5.46 and 5.51 against 5.43 (5.39 and 5.36).
     - Series from 1st and 10 were kept alive 69.6% of the time in both seeds against 69.7%
       (68.8% and 68.5%). Third downs converted on 39.6% and 39.2% of plays against 39.8% (38.4%
       and 38.1%).
     - Drives came to 21.50 and 21.49 a game against 20.96 (21.52 and 21.81), three-and-outs to
       4.49 and 4.39 against 4.26 (4.58 and 4.73), and punts to 7.60 and 7.52 against 7.28
       (7.86 and 8.04).
     - The game's total spreads as real ones do (sd 13.6 and 14.2 against 14.1), and so does
       the margin (13.9 and 14.1 against 14.0).
     - By season: 2025's points 45.6 and 46.4 against 46.0 (44.6 and 44.4), and 2026's 46.1 and
       46.3 against 46.3 (44.1 and 43.9). 2025's drives 21.36 and 21.30 against 20.60 (21.54
       and 21.69), and 2026's 21.70 and 21.73 against 21.42 (21.50 and 21.97).
   - **The classifiers** (`check`).
     - Games 0.548 and 0.543, drives 0.517 and 0.506, plays 0.564 and 0.565.
     - Step 4: 0.544 and 0.580, 0.524 and 0.509, 0.564 and 0.572. Step 1: 0.586 and 0.594,
       0.565 and 0.573, 0.569 and 0.576.
     - Every level reads nearer real than at step 1 in both seeds. On the two seeds' mean,
       every level reads nearer real than at step 4: games 0.546 against 0.562, drives 0.512
       against 0.517, plays 0.565 against 0.568. Seed 0's games read 0.548 against step 4's
       0.544, inside the 0.036 that step 4's two seeds differ by. So the step goes in.
     - What gives games away now: timeouts, snaps in the fourth quarter's last two minutes,
       drives and the pass rate (seed 0). In seed 1: drives, seconds a play in neutral
       situations, snaps in the last two minutes, kneel-downs and timeouts in the last two
       minutes.
     - Drives are given away by where they start, their seconds and their yards. Plays: a
       play's seconds (0.062 and 0.054), then the yard line, the time left in the half and
       yards.
   - **What's left** (into gaps 1, 2 and 5).
     - Drives stay 0.5 a game over (21.50 and 21.49 against 20.96), though series are now kept
       alive at the real rate. Over by season: 2025 by 0.7, 2026 by 0.3. The engine's games have
       55.1 and 55.2 series against 54.3.
     - Field goal tries: 3.74 and 3.90 a game against 4.10. 6.23% and 6.52% of the series from
       1st and 10 end in one against 6.98%, and 5.11% in both seeds end in a touchdown against
       4.95%.
     - Fourth downs: 51.2% and 51.3% convert against 54.7% (step 4 50.6% and 51.1%), from 4.1
       yards to go against 3.8.
     - Close games late: 47.2% and 48.0% of games are within 8 points with 2:00 left against
       50.8%. That was 51.2% and 50.3% at step 4, and 46.7% to 51.2% over the engine's runs
       since step 1. Defences call 0.88 and 0.90 timeouts a game in the fourth quarter's last
       two minutes against 1.03 (0.92 and 0.96). Both halves' last two minutes have 4.21 and
       4.18 timeouts a game against 4.44 (4.24 and 4.38).
     - The level is one number for every line. Around 2021–26's (+0.30), one band of real sides
       in nine lies beyond two standard errors: lines of 26 to 28 scored 1.49 over (± 0.57). The
       others are within 1.1. The level also moves by season (2021–22 −0.21, 2023–24 +0.51,
       2025–26 +0.63). So a fit's level is its two latest seasons', not the next one's.
   - **Tests** (new):
     - `test_quality_map_plays_each_line_at_the_level`;
     - `test_line_level_is_real_scoring_over_the_lines`;
     - `test_an_edge_beyond_one_weighs_a_third_play`;
     - `test_the_weakest_and_strongest_lines_are_within_reach` (lines of 14 and 32 played
       through the map; on four seeds of the map the four sides came within 1.5 points).

     `test_quality_map_solves_both_sides_together` and
     `test_team_runs_are_read_back_from_simulated_games` hand their maps the ten quality terms.
     `test_each_season_plays_at_its_own_pace` (phase 9 step 4) plays 6,400 games a run, where it
     played 800:
     - On its seed, the plain games' fourth-down calls read 0.139 over the model's, beyond the
       0.1 it allows.
     - At 800 games that reading has an sd of 0.05 to 0.06 with or without the step. It was
       beyond 0.1 on 2 of 24 seeds before the step and on 1 of 24 after (means −0.013 and
       +0.023, ± 0.011).
     - With the edge held at 0.95, the step's code plays the same games as before, draw for
       draw. The third play's draws change the stream of every game in a batch where any one
       goes past 1.
     - At 6,400 games every check holds on seeds 25 to 32 with the same bounds (at 2,400,
       3,200 and 4,800 one seed of the eight missed the slow games' upper bound).

     The full suite passes (331 tests).
   - **Team habits** (`teams`, seed 0; step 4's in brackets).
     - Run strength's league mean is now 0.006 (−0.020, real 0.005), and teams differ in it by
       0.082 (0.064, real 0.134 ± 0.011).
     - Plays a drive 6.08 (6.03, real 6.20).
     - In a game, the two teams' points correlate 0.003 (−0.033, real −0.025 ± 0.028), and their
       first downs −0.162 (−0.199, real −0.152 ± 0.027). Their yards a play correlate 0.113
       (0.089, real 0.062 ± 0.025), and their pass shares −0.381 (−0.360, real −0.315 ± 0.023).
     - The other habits moved within noise.
   - **Players** (`players`, seeds 0 to 3; the engine before the step in brackets).
     - DraftKings points a game, real 2021–26 against simulated: quarterbacks 17.33 against
       17.32 (16.88), first running backs 14.52 against 14.71 (14.18), first wide receivers
       14.45 against 14.58 (14.26), second 9.29 against 9.51 (9.17), first tight ends 8.73
       against 8.70 (8.69), and defences 6.12 against 6.32 (6.37). The quarterback's points
       spread with an sd of 8.27 against 8.52 (8.16), and reach 30 or more in 7.6% of games
       against 7.6% (7.0%).
     - Phase 8's tables: 33 of their 146 figures are more than two standard errors from real
       (40), at 1.44 standard errors from real on average (1.55). The same code moves the count
       by about 4 between sets of seeds (phase 8 step 3).
     - Now inside:
       - the quarterback's points (mean and 90th percentile);
       - yards a pass (7.05 against 7.11 ± 0.05; 6.91), with the chance part of its swing;
       - the completion rate (64.5% against 64.8%; 63.9%);
       - passing yards a game (232.0 against 234.6 ± 2.0; 228.9) and their spread within a
         team's season;
       - 2025–26's plays a game;
       - the two quarterbacks (+0.126 against +0.181 ± 0.028; +0.114), and the quarterback with
         the other side's first running back;
       - the quarterback and the first tight end with their own team's points;
       - the 25 to 28 band's points over its lines, and the defences facing the 22 to 25 band.
     - Now outside, each by 2.0 to 2.5 standard errors:
       - yards a pass's swing beyond chance within a team's season (0.68 against 0.44 ± 0.12;
         0.56);
       - sacks a game (2.32 against 2.41 ± 0.05; 2.35);
       - 2021–24's plays (61.29 a team against 61.58 ± 0.12; 61.42), and the spread of
         2025–26's plays a game;
       - the two first wide receivers (+0.034 against +0.090 ± 0.026; +0.056);
       - the quarterback with the other side's dropbacks (+0.110 against +0.160 ± 0.020;
         +0.128);
       - the defences facing offences at 19 to 22 points.
     - `players` replays 2021–26 on one fit, so every season plays at 2025–26's level (+0.63; real
       2021–26 +0.30). Its sides score 0.44 to 0.76 over their lines in each band from 16 to 31
       points (−0.27 to +0.29), and the defences facing them score less. Those at 16 or fewer
       now score with the rest (0.68 over, where before they stood out at 0.81). But they still
       score 10 or fewer less often than real ones: 31.8% of their games against 41.3% ± 3.9
       (31.7%).
   - **The walk-forward** (`ffsim walkforward --seasons Y --engines scrimmage`, each season of
     2023–26, 2026 to its week 14; 3,000 simulations a week), against phase 8 step 3's, the last
     run, on the 68 weeks both played. The difference therefore takes in phase 9 steps 2 to 4
     as well.

     | The walk-forward, 2023–26 | Step 5 | Phase 8 step 3 |
     |-|-:|-:|
     | Players: CRPS | 3.328 | 3.328 |
     | – below the 10th percentile | 8.8% | 8.7% |
     | – above the 90th | 11.1% | 11.0% |
     | – above the 99th | 1.35% | 1.31% |
     | Quarterbacks: below the 10th | 12.1% | 11.6% |
     | – above the 90th | 12.5% | 12.5% |
     | Pairs: from real, on average | 0.021 | 0.022 |
     | – more than 2 se off | 3 | 3 |
     | Stacks: CRPS | 10.184 | 10.186 |
     | – below the 10th percentile | 9.2% | 9.1% |
     | – above the 90th | 12.3% | 12.2% |
     | – above the 99th | 1.79% | 1.76% |
     | – with a bring-back: above the 90th | 11.4% | 11.4% |
     | Moneyline: Brier score (the market's 0.211) | 0.211 | 0.211 |
     | Teams over their lines, home / away (real +0.83 / +0.32) | +0.22 / +0.20 | −0.05 / −0.01 |

     - Players' CRPS is 0.0005 lower player by player (± 0.0004), and stacks' 0.0027 lower (±
       0.0009). Quarterbacks fell below their 10th percentiles in 10 more of their 1,978 games;
       the other shares moved by less.
     - The same three pairs miss: the quarterback with the second wide receiver (+0.277; real
       +0.326 ± 0.041) and with the same team's defence (−0.052; real −0.103 ± 0.045), and the
       first wide receiver with the other side's defence (−0.117; real −0.165 ± 0.044).
     - By line: the 112 sides at 16 or fewer scored 0.39 over their lines (1.01 at phase 8 step
       3; real 0.15 under ± 0.81). The 324 at 25 to 28 scored 0.30 over (0.03; real 1.66 ±
       0.52), and the 96 at 28 to 31 0.68 over (0.06 under; real 1.84 ± 0.94).
     - Each season's slates play their fit's two latest seasons' level. In 2025 and 2026 it
       matches the season's own: the sides scored 0.56 and 0.68 over their lines a side (phase
       8 step 3 0.13 under and 0.03 over), real ones 0.56 and 0.66. In 2023 it is 2021–22's
       −0.21, and the sides scored 0.30 under where real ones scored 0.29 over (0.00 before).
       In 2024 it is 2022–23's +0.12: 0.02 over, against 0.82 real (0.00).
   - **ETR's weeks** (`ffsim walkforward --seasons 2026 --weeks 10 14 --engines default hybrid
     scrimmage --projections data/raw/projections --qb-links --team-spread`, 3,000 simulations a
     week), against phase 7 step 4's run, the last on these weeks. The difference therefore
     takes in phase 8 steps 2 and 3 and phase 9 steps 2 to 4 as well. The default and the hybrid
     score as they did to the last digit, so their columns below are both runs'.

     | ETR's weeks (1,259 player-games, 52 games) | Scrimmage | Phase 7 step 4 | Default | Hybrid |
     |-|-:|-:|-:|-:|
     | Players: CRPS | 2.867 | 2.867 | 2.868 | 2.872 |
     | – below the 10th percentile | 6.0% | 6.1% | 9.6% | 8.5% |
     | – above the 90th | 11.8% | 12.3% | 12.3% | 12.9% |
     | – above the 99th | 2.14% | 2.07% | 4.85% | 3.18% |
     | Quantile score, 99th percentile | 0.235 | 0.238 | 0.314 | 0.278 |
     | Stacks (1,249): CRPS | 9.472 | 9.470 | 9.441 | 9.458 |
     | – above the 90th | 10.9% | 11.1% | 12.0% | 11.8% |
     | – above the 99th | 0.80% | 0.48% | 1.84% | 1.52% |
     | Moneyline: Brier score (the market's 0.172) | 0.175 | 0.180 | | |
     | Teams over their lines, home / away | +0.64 / +0.52 | −0.10 / −0.16 | | |

     - Players' CRPS doesn't move (+0.0001 ± 0.0013, player by player). Scrimmage's ranges stay
       ahead of the hybrid's by 0.005 (± 0.005) and of the default's by 0.001 (± 0.004).
     - Its 99th percentiles still score best of the three, a little better than before.
     - These 52 games' real teams scored 2.60 and 1.84 points over their lines, home and away.
       So the level brings the engine's sides nearer them, as it does in the moneyline's Brier
       score.
   - **The text** (`describe`, seed 0, fitted in sample; step 4's in brackets).
     - The text classifier (B) reads:
       - passes 0.533 (0.537), runs 0.579 (0.578), sacks and scrambles 0.548 (0.562);
       - punts 0.563 (0.550), kickoffs 0.541 (0.554), kicks and tries 0.525 (0.540);
       - flags 0.552 (0.559), timeouts 0.543 (0.542), whole drives 0.563 (0.574).
     - With names taken out: kicks and tries 0.536 (0.546), punts 0.528 (0.523), kickoffs 0.504
       (0.497), whole drives 0.552 (0.559).
     - The files still read back as their logs: `touchback` in every cell, `kick_formation` in
       all but one, the clock before the snap in 99.99% of cells and `pre_snap` in all but 13
       (7).
     - The game, drive and play classifiers on the files read 0.545, 0.502 and 0.561 (0.513,
       0.516 and 0.557), as on the logs. With 480 games a side, the games' sd over folds is
       0.06 (0.03); `check`'s out-of-sample games, two seeds, read 0.548 and 0.543.
6. **Slates from the plays** (gap 13). Done. A slate's points are now its games' plays. ETR's
   projections still go in through each player's share of the ball (`Season.fit`, as before),
   and each team's total stays where the engine's games put it. Nothing moves a player's points
   after the games: centring (`centre_points`) and the team draw (`team_draw`, `TEAM_SD`) are
   gone. A real slate is also the later word on who plays: on a team it has, a back, receiver
   or tight end it leaves off, or projects at 0, doesn't play. On the walk-forward players'
   CRPS falls from 3.328 to 3.283 and stacks' from 10.18 to 9.93. On ETR's weeks players' falls
   from 2.867 to 2.862, and the 99th percentile's quantile score from 0.235 to 0.225.
   - **What the slates did.**
     - On 20 December's slate (the usual run, phase 8 step 3's engine), ETR's projections for
       skill players totalled 7.3% more than the engine's own averages. Centring scaled 46% of
       them by more than 10%.
     - Most of that gap was ball the engine gave to players ETR doesn't list: 8.3% of the slate
       teams' targets and carries to backs, receivers and tight ends. For Tampa Bay it was
       41.7% (its lead back alone took 21.0 carries and 3.8 targets a game), for Miami 31.3%,
       Cleveland 27.7% and Green Bay 18.1%. The week's roster had these players active, and its
       injury report didn't list them out. Centring then scaled the players ETR does list up to
       their projections: Tampa Bay's by 1.37.
     - On ETR's weeks 10 to 14, the engine gave 0.32% of the slate teams' ball to players off
       ETR's lists, where real games gave them 0.16%. On rebuilt slates (2025's weeks 5 to 9)
       it gave them 1.96%, where real games gave them 2.03%. A rebuilt slate leaves off players
       projected under 1.5 points and those beyond a team's first four backs, six receivers and
       three tight ends, and those players do play.
   - **The engine** (`scrimmage.slates`).
     - `Season.play` returns the plays. With projections, each player's shares are fitted to
       them as before (`fit_shares`, which was `centre`). The report keeps each player's
       average before the fit (`start`) and as played (`own`). `scale` and `move` are gone, and
       so is the weekly report's `scrimmage_own`, now the same as the simulated mean.
     - `listed` (`Season.play`, `Season.players`): on a team the slate has, a back, receiver or
       tight end it leaves off, or projects at 0, is out. Their usual ball goes to the players
       it lists, as an absent regular's does (`_fill_in`), and the fit then shares it. A
       quarterback it leaves off stays, to take over. The weekly run, `ffsim simulate` and
       `ffsim replay` (`simulate_scrimmage`) play real slates this way, and so does the
       walk-forward on projections files. Rebuilt slates don't.
     - The team draw is gone. With the plays as they are, every size of it scored worse (below).
   - **20 December again** (3,000 slates, seed 11; the usual run's in brackets).
     - Skill players' projections total 0.998 of the engine's averages (1.073). The median
       player's average is on their projection (1.00; 1.06), and 28% are more than 10% off it
       (46%): 36% of those projected 3 points or less, 13% of those projected over 15.
     - ETR's projections for each team's backs, receivers and tight ends, over the engine's
       averages, run from 0.85 (Indianapolis) to 1.08 (Atlanta and Baltimore). They ran from
       0.92 to 1.41. Tampa Bay's is 1.05, Green Bay's 1.01, and Cleveland's and Miami's 1.03.
     - The median quarterback averages 0.96 of their projection, and the median defence 0.91.
       The passing and the defences are the games', and the shares don't move them.
   - **The measure.** Scrimmage's points for every week of step 5's walk-forward and of ETR's
     weeks were saved as played, with step 5's engine, seeds and share fit. Centred again with
     the team draw, they give step 5's walk-forward to the last digit. ETR's weeks were played
     again with the slate's list of who plays. Step 6's code gives a rebuilt week's saved
     points to the last digit. A standard error is that of a paired difference, from how it
     varies across players or stacks.
   - **The team draw**, sized again on the plays as they are (the CRPS columns over no draw):

     | The team draw | 0 | 0.05 | 0.10 | 0.15 |
     |-|-:|-:|-:|-:|
     | 2023–26: players' CRPS | 3.283 | +0.0001 ± 0.0001 | +0.0005 ± 0.0002 | +0.0016 ± 0.0004 |
     | – stacks' CRPS | 9.930 | −0.0000 ± 0.0003 | +0.0034 ± 0.0011 | +0.0178 ± 0.0024 |
     | – stacks above the 90th / 99th | 13.5% / 1.74% | 13.3% / 1.64% | 12.7% / 1.26% | 11.7% / 0.81% |
     | – pairs from real (more than 2 se off) | 0.022 (3) | 0.020 (3) | 0.019 (3) | 0.026 (5) |
     | ETR's weeks: players' CRPS | 2.862 | +0.0003 ± 0.0002 | +0.0010 ± 0.0008 | +0.0026 ± 0.0017 |
     | – stacks' CRPS | 9.445 | +0.0015 ± 0.0016 | +0.0079 ± 0.0056 | +0.0279 ± 0.0117 |
     | – stacks above the 90th / 99th | 11.4% / 0.72% | 11.3% / 0.72% | 10.8% / 0.40% | 10.1% / 0.16% |

     - Every draw scores worse than none, on both sets.
     - On 2023–26 a draw does bring in the stacks' top. But the excess comes from each
       season's fit's level, not from the plays:
       - 2023's slates play at 2021–22's level. Their players average 6.5% under their real
         points, and 16.7% of 2023's stacks land above their 90th percentile.
       - 2025's fit plays 2025's own level. Its plays average 0.8% over real points, and its
         stacks land above their 90th percentile 9.6% of the time, above their 99th 1.1% and
         below their 10th 11.2%.
   - **The walk-forward** (step 5's weeks: each season of 2023–26, 2026 to its week 14, at
     3,000 simulations a week; 68 weeks, 21,241 player-games and 24,216 stack-games). The games
     are step 5's, so the moneyline's Brier score (0.211) and the teams' points over their
     lines stay.

     | The walk-forward, 2023–26 | Step 6 | Step 5 |
     |-|-:|-:|
     | Players: CRPS | 3.283 | 3.328 |
     | – below the 10th percentile | 8.7% | 8.8% |
     | – above the 90th | 11.3% | 11.1% |
     | – above the 99th | 1.22% | 1.35% |
     | – quantile score, 99th percentile | 0.234 | 0.258 |
     | Quarterbacks: CRPS | 4.417 | 4.566 |
     | – below the 10th | 12.0% | 12.1% |
     | – above the 90th | 11.4% | 12.5% |
     | Pairs: from real, on average | 0.022 | 0.021 |
     | – more than 2 se off | 3 | 3 |
     | Stacks: CRPS | 9.930 | 10.184 |
     | – below the 10th percentile | 9.1% | 9.2% |
     | – above the 90th | 13.5% | 12.3% |
     | – above the 99th | 1.74% | 1.79% |
     | – with a bring-back: above the 90th | 12.9% | 11.4% |

     - Players' CRPS is 0.045 lower player by player (± 0.005), and stacks' 0.253 lower
       (± 0.019).
     - By position: quarterbacks 0.148 lower (± 0.031), backs 0.057 (± 0.010), wide receivers
       0.034 (± 0.008), defences 0.024 (± 0.007) and tight ends 0.009 (± 0.008).
     - Phase 4 step 2 found the same, before the share fit: the walk-forward's projections miss
       each team's total by more than the games, which are played to the line (3.260 on the
       engine's own averages, against 3.328 centred).
     - The plays average 0.967 of real points; centred, they averaged 0.989, the projections'.
       Backs, receivers and tight ends are 4.3% to 4.8% under, quarterbacks 0.7% under and
       defences 2.5% over.
     - By season, the plays average 0.935, 0.956, 1.008 and 0.972 of real points.
     - The same three pairs miss: the quarterback with the second wide receiver (+0.262; real
       +0.328 ± 0.041) and with the same team's defence (−0.056; real −0.109 ± 0.045), and the
       first wide receiver with the other side's defence (−0.119; real −0.164 ± 0.044).
   - **ETR's weeks** (the weeks of step 5's `ffsim walkforward --seasons 2026 --weeks 10 14
     --engines default hybrid scrimmage --projections data/raw/projections --qb-links
     --team-spread`, 3,000 simulations a week). The default and the hybrid are that run's.

     | ETR's weeks (1,259 player-games, 52 games) | Step 6 | Step 5 | Default | Hybrid |
     |-|-:|-:|-:|-:|
     | Players: CRPS | 2.862 | 2.867 | 2.868 | 2.872 |
     | – below the 10th percentile | 6.1% | 6.0% | 9.6% | 8.5% |
     | – above the 90th | 12.3% | 11.8% | 12.3% | 12.9% |
     | – above the 99th | 1.99% | 2.14% | 4.85% | 3.18% |
     | Quantile score, 99th percentile | 0.225 | 0.235 | 0.314 | 0.278 |
     | Stacks (1,249): CRPS | 9.445 | 9.472 | 9.441 | 9.458 |
     | – below the 10th percentile | 8.6% | 7.0% | 7.3% | 8.3% |
     | – above the 90th | 11.4% | 10.9% | 12.0% | 11.8% |
     | – above the 99th | 0.72% | 0.80% | 1.84% | 1.52% |
     | Pairs: from real (more than 2 se off) | 0.066 (1) | 0.058 (1) | | |

     - Players' CRPS is 0.005 lower player by player (± 0.009). The 99th percentile's
       quantile score is 0.010 lower (± 0.006).
     - Scrimmage's players now score 0.006 (± 0.010) better than the default's and 0.010
       (± 0.010) better than the hybrid's, and its 99th percentiles 0.089 (± 0.019) and 0.054
       (± 0.014) better.
     - Tight ends are 0.020 worse (± 0.011) and defences 0.053 better (± 0.047).
     - The pair off is the first backs across the game, as before (−0.084; real +0.121 ±
       0.196).
     - The slate's list of who plays doesn't change the games, only who gets the ball:
       defences score as they did without it to the last digit. Played without it, the
       players score 0.005 (± 0.003) better (2.857). On these weeks the list moves 0.3% of
       the ball; on 20 December it moved 8.3%.
   - **Tests**:
     - `test_a_real_slate_lists_who_plays` (new, `tests/test_slates.py`): a listed slate's team
       plays without the back and receiver it leaves off or projects at 0, and their ball goes
       to the players it lists. The quarterback it leaves off still throws, and a team it
       doesn't have is as it was.
     - `test_shares_fitted_to_projections` now projects one team's backs, receivers and tight
       ends for half as much again as its games give them. Together they stay within 0.15 (in
       logs) of what the games give them. A slate played with projections comes out as the
       games' plays with the fitted shares, to the last digit, and the report holds `start`
       and `own`.
     - `test_scrimmage_engine_keeps_the_books` (`tests/test_replay.py`) checks that the weekly
       run plays its slate as a real one (`listed`).
     - `test_points_centred_on_the_projection` and `test_a_teams_players_drawn_together` went
       with what they tested.

     The full suite passes (330 tests).
   - **What's left** (into gaps 5 and 13).
     - Each season's slates play their fit's level (gap 5). On slates the level now shows in
       the points: 2023's average 6.5% under real ones.
     - A team's quarterback and defence are the games'. On 20 December the median
       quarterback averaged 0.96 of ETR's projection, and the median defence 0.91. Where ETR
       projects a team's passing above the games', its quarterback stays below the projection.
     - On ETR's weeks real games gave 0.16% of the ball to players ETR doesn't list, which the
       engine now gives to the players it does.
7. **The verdict again** (phase 8 step 5). Done: the default simulator leaves the usual run,
   and the hybrid and Scrimmage stay. Taken again on six weeks, phase 7's rule finds
   Scrimmage's top-1% log score 0.87 ± 0.27 (x1000) above the default's, 3.2 standard errors,
   and 0.55 ± 0.38 above the hybrid's. Its 99th percentiles still score best on ETR's weeks.
   `ffsim week` without `--engine` now runs the hybrid and Scrimmage. `check`, `teams` and
   `players` give step 5's figures line for line, since step 6 changed no game.
   - **The data.** The nflverse files were fetched again on 22 December, with 2026's week 15
     (16 games, all scored; one a 13–13 tie). Weeks 1 to 14 are as before, less 14 player rows
     nflverse dropped. FTN's charting has 15 of the week's 16 games, and 2026's participation
     isn't published. The walk-forwards and the replays ran on these files. `check`, `teams`
     and `players` ran on the files through week 14, which steps 1 to 5 were measured on.
   - **Games** (`check`, seeds 0 and 1): games 0.548 and 0.543, drives 0.517 and 0.506, plays
     0.564 and 0.565, as at step 5. Step 1's baseline was 0.586 and 0.594, 0.565 and 0.573,
     and 0.569 and 0.576. On the two seeds' mean, games read 0.546 against 0.590, drives 0.512
     against 0.569 and plays 0.565 against 0.573. What gives them away is as step 5 found.
   - **Team habits and players** (`teams`, seed 0; `players`, seeds 0 to 3) are step 5's
     tables line for line. 33 of phase 8's 146 figures lie more than two standard errors from
     real, at 1.44 standard errors on average.
   - **The walk-forward from 2023 on.** Each season of 2023–26 at 3,000 simulations a week,
     2026 to its week 15: 69 weeks, 21,560 player-games and 24,572 stack-games. Step 6's 68
     weeks give its figures to the last digit, so only week 15 was played. Against step 5's,
     before slates were their games' plays:

     | The walk-forward, 2023–26 | Step 7 (69 weeks) | Step 5 (68 weeks) |
     |-|-:|-:|
     | Players: CRPS | 3.283 | 3.328 |
     | – below the 10th percentile | 8.7% | 8.8% |
     | – above the 90th | 11.3% | 11.1% |
     | – above the 99th | 1.21% | 1.35% |
     | – quantile score, 99th percentile | 0.233 | 0.258 |
     | Quarterbacks: CRPS | 4.424 | 4.566 |
     | – below the 10th | 12.1% | 12.1% |
     | – above the 90th | 11.5% | 12.5% |
     | Pairs: from real, on average | 0.021 | 0.021 |
     | – more than 2 se off | 3 | 3 |
     | Stacks: CRPS | 9.909 | 10.184 |
     | – below the 10th percentile | 9.1% | 9.2% |
     | – above the 90th | 13.4% | 12.3% |
     | – above the 99th | 1.71% | 1.79% |
     | – with a bring-back: above the 90th | 12.9% | 11.4% |

     - Week 15 alone (319 player-games): CRPS 3.258, the 99th percentile's quantile score
       0.195, and stacks' CRPS 8.485.
     - The plays average 0.967 of real points. Scrimmage's chance of a home win scores 0.2113
       (Brier), against the moneyline's 0.2115.
     - The same three pairs miss: the quarterback with the second wide receiver (+0.262; real
       +0.328 ± 0.040) and with the same team's defence (−0.056; real −0.106 ± 0.044), and
       the first wide receiver with the other side's defence (−0.119; real −0.166 ± 0.043).
   - **ETR's weeks** (`ffsim walkforward --seasons 2026 --weeks 10 15 --engines default hybrid
     scrimmage --projections data/raw/projections --qb-links --team-spread --out out/wf_etr`,
     3,000 simulations a week). Weeks 10 to 14 give step 6's figures: Scrimmage's to the last
     digit, and the default's and the hybrid's within 0.001 for every player. Week 15 is 20
     December's slate on its last projections (`2026-12-20_v4.csv`), with 259 of its 309
     players played.

     | ETR's weeks 10–15 (1,518 player-games, 63 games) | Default | Hybrid | Scrimmage |
     |-|-:|-:|-:|
     | Players: CRPS | 2.861 | 2.864 | 2.847 |
     | – below the 10th percentile | 10.3% | 9.3% | 6.3% |
     | – above the 90th | 11.7% | 12.3% | 11.6% |
     | – above the 99th | 4.41% | 2.90% | 1.78% |
     | Quantile score, 99th percentile | 0.297 | 0.264 | 0.217 |
     | – over Scrimmage's (± se) | +0.080 ± 0.015 | +0.047 ± 0.011 | |
     | Quarterbacks: CRPS | 4.621 | 4.616 | 4.583 |
     | Stacks (1,502): CRPS | 9.296 | 9.299 | 9.226 |
     | – below the 10th percentile | 7.6% | 8.6% | 8.6% |
     | – above the 90th | 11.2% | 11.0% | 10.4% |
     | – above the 99th | 1.60% | 1.27% | 0.60% |
     | – with a bring-back: above the 90th | 12.4% | 12.4% | 10.3% |
     | Pairs: from real (more than 2 se off) | 0.085 (2) | 0.106 (2) | 0.074 (2) |

     - Scrimmage's players score 0.014 (± 0.011) better than the default's and 0.017
       (± 0.011) better than the hybrid's, and its stacks 0.070 (± 0.034) and 0.072
       (± 0.035). By position it trails only on tight ends, by 0.012 and 0.015.
     - Week 15 alone (259 player-games, 11 games): Scrimmage's CRPS is 2.773, against 2.826
       for the default and 2.825 for the hybrid. Its 99th percentiles score 0.179, against
       0.217 and 0.192.
     - Scrimmage's two pairs off are the first back with the first wide receiver (−0.038;
       real +0.142 ± 0.177) and the first backs across the game (−0.081; real +0.112 ±
       0.178).
     - Its chance of a home win scores 0.184 (Brier) against the moneyline's 0.183.
   - **The replays** (`ffsim replay --out out/replay`, 20,000 slates for each simulator and
     20,000 lineups of each set a week). The opponent field was refitted on 18 December
     (after phase 7), which changed every simulator's drawn lineups and fields, so all three
     simulators were replayed. Week 15 is 20 December's slate, with drawn lineups only. A
     week took 16 to 20 minutes, beside the walk-forwards and `check`. The top-1% log score
     (x1000, against a constant chance; higher is better), with phase 7's in brackets:

     | Week | Default | Hybrid | Scrimmage |
     |-|-:|-:|-:|
     | 10 (15 November) | +1.12 (+0.76) | +2.00 (+1.31) | +1.75 (+1.46) |
     | 11 (22 November) | −1.16 (−0.50) | −0.62 (−0.03) | −0.87 (−1.00) |
     | 12 (29 November) | −1.02 (−1.07) | −1.55 (−1.55) | −0.06 (−1.06) |
     | 13 (6 December): drawn, real, the week | −2.68, −2.17, −2.43 (−2.38) | −2.18, −1.55, −1.87 (−1.81) | −1.86, −1.29, −1.57 (−1.58) |
     | 14 (13 December): drawn, real, the week | −0.70, +0.16, −0.27 (−0.05) | −0.31, +0.22, −0.04 (+0.10) | −0.13, +0.31, +0.09 (+0.22) |
     | 15 (20 December) | +1.07 | +1.27 | +3.17 |
     | Average | −0.45 (−0.65) | −0.14 (−0.39) | +0.42 (−0.39) |

     - Scrimmage is ahead of the default in all six weeks and of the hybrid in four. The
       hybrid is ahead of the default in five.
     - On phase 7's five weeks alone, Scrimmage is 0.62 ± 0.13 above the default and 0.29 ±
       0.32 above the hybrid (at phase 7, 0.26 ± 0.24 and 0.00 ± 0.25). Week 15 adds the
       widest lead: +3.17 for Scrimmage, against +1.07 and +1.27.
     - The default and hybrid simulators are as they were at phase 7. Their weeks moved by
       −0.67 to +0.69, so that is what the refitted field and its new lineups move a week
       by. Scrimmage's weeks moved by −0.13 to +0.99, most on week 12.
     - Scrimmage's top fifth of the drawn lineups finished in the top 1% 1.25% of the time,
       against 0.88% for the default's, 0.99% for the hybrid's and 1.04% for all. Of the real
       lineups (two weeks), its top fifth finished there 1.27% of the time, against 0.96%,
       1.14% and 1.05%.
     - Where Scrimmage and the default disagreed, the drawn lineups that only Scrimmage rated
       in its top fifth finished in the top 1% 1.39% of the time, against 0.71% for those only
       the default did. On the real lineups it was 1.38% against 0.77%.
   - **The verdict** (`ffsim verdict`: six weeks, a week replayed with both sets counted once).
     - Scrimmage's log score is 0.55 ± 0.38 above the hybrid's, the better current
       simulator's, so it is no more than one standard error below it. Its 99th percentiles
       score best on ETR's weeks (0.217, against 0.264 for the hybrid and 0.297 for the
       default). So Scrimmage stays in the usual run.
     - It beats the default by 0.87 ± 0.27, 3.2 standard errors. That is more than two, so
       the default leaves the usual run. It beats the hybrid by 1.5 standard errors, so the
       hybrid stays. The hybrid is 0.31 ± 0.20 above the default.
     - Read otherwise, the default still leaves, and the hybrid still stays:
       - with each replay counted as a week of its own (eight), Scrimmage is 0.80 ± 0.21
         above the default (3.8 standard errors) and 0.47 ± 0.28 above the hybrid (1.7);
       - on drawn lineups alone, 0.90 ± 0.26 (3.5) and 0.57 ± 0.37 (1.5);
       - without week 15, 0.62 ± 0.13 (4.8) and 0.29 ± 0.32 (0.9).
     - Over the six weeks Scrimmage's top-1% chances beat a constant chance (+0.42 ± 0.71),
       though not beyond noise. The hybrid's and the default's fall short (−0.14 ± 0.63 and
       −0.45 ± 0.56).
   - **The usual run.**
     - `ffsim week` without `--engine` runs the hybrid and Scrimmage (`WEEK_ENGINES["usual"]`
       in `cli.py`). It grades both sets on both simulators' fresh slates against one field.
       Then it ranks the set that does better on average and fills the open entries with it,
       as before. Without its data the run skips Scrimmage with a note.
     - `--engine both` runs the default and hybrid simulators, the usual run before Scrimmage
       joined it. `--engine all` runs all four, and `--engine classic` the default alone.
     - The run hasn't been timed without the default yet. At phase 7 step 4 the default's
       part took 13 of the 39 minutes, building its pick's field and the grading field. The
       hybrid's part now builds the grading field.
   - **Tests.** `test_the_usual_weekly_run_has_scrimmage` (`tests/test_ffsim.py`) now finds the
     hybrid and Scrimmage in the usual run, and the hybrid alone when Scrimmage's data are
     missing. `both` and `all` are as before. The full suite passes (330 tests).
   - **What's left: taking it again.**
     - 20 December's final standings add real lineups to week 15. Delete
       `out/replay/2026-15.csv.gz` first, so that `ffsim replay` plays it again. November's
       standings would add real lineups to weeks 10 to 12.
     - Each week played: keep its projections at lock in `data/raw/projections` and refresh
       the nflverse data. Then run the walk-forward with the new week (`--weeks 10 N`; weeks
       done are kept), `ffsim replay` (weeks replayed are kept) and `ffsim verdict`.
     - `ffsim verdict` still sets Scrimmage against both current simulators
       (`replay.CURRENT`), so the default's line stays as a reference. If Scrimmage beats
       the hybrid by more than two standard errors, the hybrid leaves too.
     - `check`, `teams` and `players` now replay 2026's week 15 as well (its files are in
       `data/raw`): 16 games more than steps 1 to 7 replayed.

## Data

| Source | What it gives | Status |
|--------|---------------|--------|
| nflverse play-by-play, 2016–2026 | Every play, the clock, betting spread and total | Have |
| nflverse rosters | Player IDs; who was on the active roster each week | Have (weekly rosters, 2016–2026) |
| nflverse injury reports | Who was listed Out or Doubtful each week | Have: 2016–2026 (phase 4) |
| nflverse snap counts and player IDs | Who took an offensive snap in each game; NFL player IDs through `players.csv` | Have: 2021–2026 (phase 3) |
| nflverse participation and FTN charting | Who was on the field, personnel, play-action | Have: participation 2021–2025 (published after each season; from 2016 upstream), FTN charting 2022–2026 (play-action from step 4) |
| nflverse schedule | Every game's spread, total and moneylines, the coming week's included | Have (phase 4) |
| ETR projections | Mean, floor, ceiling, ownership | Have: weeks 10 to 15 of 2026 (15 November to 20 December; 6 and 13 December in 13 and 5 versions through the week), each new week as it's uploaded |
| Odds feed with player props | Prop lines and prices | Needs an API key |
| DraftKings contest standings | Every entry's lineup; each player's ownership and points | Have: the Flea Flickers of 6 and 13 December, final, in `data/raw/contests/` (13 December's as first downloaded before the late games too, in `snapshots/`), not committed (they hold entrants' usernames); the November ones wanted (phase 6) |
