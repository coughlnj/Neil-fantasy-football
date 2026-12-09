# Game simulator (nflsim): plan and progress

## The goal

A simulator that plays an NFL game snap by snap, with the game clock, play clock,
timeouts, play calling by situation and by team, and who gets the ball. Its
play-by-play should be impossible to tell from a real one, and its outcomes, for
teams and for players, should be realistic. It should use every public input we can
get: betting lines, player props, and ETR's mean, floor and ceiling projections.

## Where it lives

`src/nflsim/` is a separate package in this repository. `ffsim` will use it, and
`nflsim` never imports `ffsim`.

It stays in this repository for now because it shares the play-by-play download and
the test setup, and its first user is the weekly slate run. While the interfaces are
still changing, one repository means one change instead of two that have to be
coordinated. Because the dependency runs one way, the package can be split out with
its history (`git subtree split --prefix=src/nflsim`) whenever it is worth having on
its own.

## How "can't tell the difference" is measured

```
pip install -e ".[dev,sim]"
python -m nflsim check                    # fit, replay 2025-26, report (several minutes)
pytest tests/test_nflsim.py               # rules every simulated game must obey
```

`check` fits the models and replays every 2025–26 regular-season game twice, each
with its betting line and each team's pass lean and pace. It then trains a
classifier (gradient-boosted trees, 5-fold cross-validation) to tell real from
simulated at three levels:

- **Games.** Plays, pass rate, yards per play, points, margin, drives, three-and-outs,
  punts, turnovers, sacks, penalties, fourth-down tries, timeouts (and when they were
  called), spikes, kneel-downs, snaps in the last two minutes, seconds per play,
  overtime.
- **Drives.** How each started and ended, plays, yards, first downs, seconds used.
- **Single plays.** Situation, play type, yards, the clock before and after, how the
  clock stood at the snap, and time used.

The score is the AUC: 0.5 means the classifier cannot tell, and real against real
lands at about 0.48. The command also prints real and simulated means and spreads
side by side, and which features give the simulation away.

The real and simulated play-by-play share one event format (`nflsim/log.py`). It
has one row per snap or timeout, with the clock recorded in whole seconds as the
official play-by-play records it.

## Progress

Classifier AUC, real 2025–26 games against simulated ones (0.5 = cannot tell):

| Stage | Games | Drives | Plays |
|-------|------:|-------:|------:|
| First version, no betting lines | 0.996 | 0.73 | 0.97 |
| Replaying each game with its line | 0.90 | 0.70 | 0.95 |
| Clock, timeout and kneel-down rules | 0.80 | 0.62 | 0.95 |
| Clock recorded in whole seconds, as the official play-by-play does | 0.79 ± 0.06 | 0.61 | 0.65 |

Box scores against the current play-by-play simulator (`ffsim.pbp`). The same
2025–26 games were each replayed four times; 902 real team-games:

| Per team per game | Real | Old engine | New engine |
|-------------------|-----:|-----------:|-----------:|
| Classifier AUC (real vs real: 0.48) | – | 0.61 | 0.63 |
| Points | 22.8 | 22.3 | 22.4 |
| Plays | 60.7 | 61.3 | 62.6 |
| Dropbacks | 36.5 | 37.0 | 37.9 |
| Completion rate | 64.6% | 64.1% | 62.9% |
| Yards per pass attempt | 7.18 | 7.08 | 6.86 |
| Interceptions | 0.72 | 0.78 | 0.88 |
| Sacks | 2.39 | 2.48 | 2.70 |
| Punts | 3.66 | 4.05 | 4.20 |
| Rushing yards | 116 | 118 | 117 |
| Game total points, sd | 14.0 | 13.8 | 13.6 |
| Winning margin, sd | 14.0 | 13.5 | 14.5 |

The new engine's box scores are about as realistic as the old engine's, and it also
produces a full play-by-play the old engine cannot: real clock management, timeouts,
the two-minute warning, hurry-up, spikes, kneel-downs and overtime rules. It is not
yet better on box scores. Its main giveaway is the first gap below.

## What the engine does now

- **Clock.** Each play's duration from snap to whistle depends on the play type and
  yards, fitted from plays that ended with the clock stopped. Time between plays is
  drawn from real snaps in the same situation: whether the clock was running,
  stopped or restarting after the ball went out of bounds; six windows of the game;
  five score groups. Recent seasons only. The engine has the two-minute warning,
  quarter ends, the out-of-bounds rule inside the last two minutes of the first half
  and the last five of the second, and full play-clock runoff after a kneel-down.
- **Decisions.** All fitted to real games: pass or run; fourth down (go, field goal or
  punt); field-goal accuracy; going for two. Timeouts by the defence and by the
  offence. Kneel-downs, including the victory formation when the clock can be run
  out. Spikes. Last-second field goals on early downs.
- **Outcomes.** Play results are real plays drawn from 120 situations (play type ×
  down × distance × field zone). This covers yards, completions, sacks, scrambles,
  turnovers, touchdowns, penalties and out-of-bounds. Punts, kickoffs (under the
  current kickoff rules) and penalties are drawn from their own real pools.
- **Team strength.** A team's edge is set from the spread and total. It draws a
  second play and keeps the better one (or the worse one) in proportion to that edge.
  Each team also gets its own pass lean and pace from the season so far.
- **Overtime.** The current rules: a 10-minute period with two timeouts each in the
  regular season, 15-minute periods in the playoffs. Both teams get the ball, and a
  defensive score on the first possession wins.

## Known gaps, biggest first

Measured on the 2025–26 replays (each game four times) against the real games.
Figures are per game, real first.

1. **Too many plays:** 121 against 125 (rush and pass plays in regulation: 118.2
   against 122.0), 21.0 drives against 22.5, 7.2 punts against 8.4. The pace at
   normal tempo is right: 33.5 seconds from whistle to snap in both. The extra plays
   come from clock the engine stops or skips where real teams let it run:
   - **Timeouts in the source data** (gap 2) teach the engine stoppages in the wrong
     places. Fixing the data alone removes about a quarter of the extra plays.
   - **Time before a timeout.** In the first three quarters, teams call timeouts late
     in the play clock. Real offences let 37 seconds run after the previous play and
     defences 26. The engine lets 16 and 4 run. It draws that time from one pool
     shared with last-two-minute timeouts, which come at once. That costs about 20
     seconds a game.
   - **Quarter ends.** With 30–40 seconds left after a play in the first or third
     quarter, real offences snap again 28% of the time and the engine 66%. With 20–30
     seconds left it is 8% against 15%. Real games leave 80 seconds a game on the
     clock at quarter ends, the engine 59.
   - **Weaker offences.** To score the points the betting lines imply, the offences
     are handicapped: average quality −0.11. At neutral quality the engine scores 24.3
     points a team against 22.5 implied, about what its 7% extra drives would give.
     The handicap adds incompletions (1.3 more a game), interceptions and sacks. Those
     stop the clock or end drives early, so the handicap feeds the extra plays.
   - **Backed-up offences.** Inside their own 5, real offences are sacked on 0.8% of
     snaps and simulated ones on 4.1%. Safeties: 0.04 a game against 0.14.
2. **Too few timeouts:** 7.3 in regulation against 6.3. Most of this comes from the
   source data. nflverse stamps each timeout with the clock when it was called. But it
   lists 69% of them one row late, after the play snapped at that clock. Read in that
   order, timeouts called before a touchdown or field goal look like timeouts before
   the kickoff: 0.9 a game, at a point where the engine makes no decision. Timeouts
   called before a kneel-down look like timeouts after it.

   With the timeouts put back and the models refitted, the engine calls 6.9. The rest
   are missing in the last two minutes of each half, where simulated offences don't
   manage the clock. Take drives that start with 0:45–2:00 left in the first half at
   the offence's own 40 or worse: 14% of real ones let the half run out, against 28%
   simulated. Defences also call timeouts after kneel-downs when the offence can run
   out the clock anyway: 2% real, 10% simulated.
3. **Spikes:** 0.32 a game against 0.19. A chance to spike is a snap on a running
   clock in the last two minutes of a half, with the offence not ahead in the fourth
   quarter. Real offences spike on 9% of chances and simulated ones on 5%. With no
   timeouts left, it is 35% against 21%. The engine draws the time before the next
   snap before it decides to spike. So a team that should hurry and spike lets the
   clock run instead, sometimes until it runs out.
4. **Carry-over.** There is no gap within drives. Consecutive plays in real drives are
   no more related than in the engine: the correlation of yards beyond expectation is
   +0.001 in both. The gap is between the two teams in a game. Real games share
   conditions, such as weather, officials and pace, that move both offences together.
   The engine's two scores pull slightly apart: total points sd 14.0 real against 13.6,
   winning margin sd 14.0 against 14.5.

## Plan

### Phase 1b: close the known gaps (next)

Do these in order. Measure each step three ways:

- `check`, whose classifier AUCs are now 0.79 for games, 0.61 for drives and 0.65 for
  plays.
- The box-score table above.
- The gap diagnostics, which move into `check` as a report first.

Keep a step only if it doesn't make the others worse.

1. **Put timeouts where they were called** (`realdata.py`). Find each timeout whose
   clock equals the event listed before it while the clock moves before the event
   after it. Move it to just before that earlier event. This moves 69% of 2021–26
   timeouts. Afterwards the clock moves between a timeout and the next event 0.8% of
   the time, as it should: the clock can't run from a timeout to the snap. A
   prototype refit gives these figures (real in brackets):
   - 6.9 timeouts (7.3)
   - 120.9 rush and pass plays (118.2)
   - 22.2 drives (21.0)

   Small.
2. **Time before a timeout, by window.** Fit it by caller and by the tempo windows:
   normal, the last two minutes of the first half, the fourth quarter, and overtime.
   Targets: 37 seconds for offences and 26 for defences early in games, 13 and 3 late.
   Small.
3. **Quarter ends.** Fit the chance that the offence snaps again before the end of the
   first or third quarter, from the seconds left when the play ends. Otherwise the
   quarter runs out. Target: 80 seconds left a game. Small.
4. **Clock management late in a half.** This is the main step, and it also fixes
   spikes. After each play that leaves the clock running late in a half, the offence
   makes one choice: hurry (no-huddle), normal, spike or timeout. The choice is fitted
   to real snaps. The time before the snap is then drawn for that choice, from real
   no-huddle snaps, real spikes or step 2's timeout pool. The defence's timeout
   decision still comes first.

   The timeout and kneel models get two new inputs: whether the offence can run out
   the clock (the victory-formation arithmetic) and whether the last snap was a
   kneel-down. The hurry-or-normal choice also applies at normal tempo. Real no-huddle
   use runs from 5% of plays when ahead to 14% when down 9 or more; the engine's is a
   flat 10%. Targets:
   - 7.3 timeouts a game, 2.8 of them in the last two minutes of the first half
   - 0.32 spikes a game
   - 14% of late first-half drives letting the half run out
   - defence timeouts after 2% of kneel-downs
   - no-huddle use by score as in real games

   Then check how close games are with 2:00 left. Real games tighten between 5:00 and
   2:00: within 8 points 47% of the time at 5:00 and 51% at 2:00. Simulated ones go
   from 48% to 46%. If that persists, draw plays in the last five minutes from real
   late-game plays, by score. Medium to large.
5. **Backed-up offences.** Give the play pools a zone for the offence's own 1–5.
   Targets: sacks on about 1% of snaps there, 0.04 safeties a game. Small.
6. **Recalibrate team strength.** Re-run the QualityMap. The handicap should move
   toward zero. If the engine still scores too much at neutral quality, weight the
   play pools toward recent seasons. Targets per team per game:
   - 60.7 plays
   - 3.66 punts
   - 64.6% completions
   - 2.39 sacks
   - 0.72 interceptions

   Small.
7. **Game conditions.** If total points sd is still below real and margin sd above,
   add a per-game factor that moves both offences together. Size it so the two teams'
   points are uncorrelated, as in real games; the engine's correlation is −0.06. Plays
   within a drive stay independent. Small.

Steps 1–3 come first because they fix how the data are read and how the clock runs.
Every extra play also adds to the handicap in step 6, and the handicap in turn adds
plays. Step 4 needs the clean timeout data from step 1.

### Phase 2: who calls what (team and coach tendencies)

- Pass rate over expected by team, extended to situations: early downs, the red
  zone, the two-minute drill, leading and trailing.
- Fourth-down and two-point aggressiveness by head coach, shrunk toward the league.
- Tempo: no-huddle rate and seconds per play by team, and hurry-up when trailing.
- Shotgun, play-action and personnel groupings by team, needed for player usage in
  phase 3.
- Measure: pass rate by situation per team, real against simulated; the drive- and
  play-level classifier, team by team.

### Phase 3: players

- Who is on the field in each situation (participation data). Target and carry
  shares when on the field: red zone, third down, two-minute drill.
- Player profiles: depth of target, catch rate, yards after catch, yards per carry. A
  quarterback's sack, scramble and interception tendencies.
- Defences: pass rush, coverage, run defence.
- Players leaving games partway through (the old engine's model carries over).
- Measure: each player's box-score distribution against real ones (mean, spread,
  90th percentile), and correlations between teammates and with opponents.

### Phase 4: markets and projections

- Lines: the spread and total set team strength already. The moneyline serves as a
  check.
- Player props (passing, rushing and receiving yards; receptions; attempts;
  touchdowns): the line and its over/under prices give a median and a probability
  for each player. These become targets for that player's simulated distribution.
  This needs an odds feed that carries player props (for example The Odds API, which
  needs an API key).
- ETR mean, floor and ceiling: calibrate each player's simulated distribution to all
  three, not just the mean as the old engine does.
- Method: adjust usage and efficiency until simulated medians and percentiles match
  the props and projections, keeping team totals on the line.
- Measure: over a season, how often players went over their simulated median (it
  should be 50%), and coverage of ETR's floor and ceiling.

### Phase 5: a play-by-play that reads like the real one

- Descriptions in the official style, for example "(12:34) (Shotgun) J.Allen pass
  short right to K.Coleman to BUF 45 for 8 yards (T.Smith)." This includes formation,
  tacklers and penalty text.
- Measure: a classifier on the description text.

### Phase 6: the opponent field

- Check the field generator against the real contest standings we have from several
  weeks: stack rates, ownership, salary used and duplicate lineups. Adjust it where it
  differs.

### Phase 7: use it for the slate

- `ffsim simulate --engine nflsim`, writing the same output file as the other engines.
- Walk-forward test against the current engines on past weeks before it becomes a
  default.

## Data

| Source | What it gives | Status |
|--------|---------------|--------|
| nflverse play-by-play, 2016–2026 | Every play, the clock, betting spread and total | Have |
| nflverse rosters | Player IDs | Have (weekly rosters) |
| nflverse participation and FTN charting | Who was on the field, formation, personnel | To fetch; which seasons are covered still to check |
| ETR projections | Mean, floor, ceiling, ownership | Have, weekly |
| Odds feed with player props | Prop lines and prices | Needs an API key |
