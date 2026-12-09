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

1. **Too many plays.** The engine runs 125 plays a game against 121 real. To score the
   right number of points the offences then have to be made slightly worse. That
   adds sacks, interceptions, punts and three-and-outs, the giveaways in the table
   above. About two minutes of game clock go unused. The likely sources are time left
   over at quarter ends, penalties, and a neutral pace about 1% fast. Fixing this
   first should bring the box scores level with the old engine's or better.
2. **Too few timeouts:** 6.4 a game against 7.4. The timeout decisions match real ones
   situation by situation, but simulated games are less often close late. Defences
   also call timeouts after kneel-downs too often (34% against 15%).
3. **Spikes:** half as common as in real games.
4. **Plays are independent given the situation.** There is no carry-over within a
   drive beyond down, distance, score and clock.

## Plan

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
