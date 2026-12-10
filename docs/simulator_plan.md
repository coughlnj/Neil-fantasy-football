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
side by side, which features give the simulation away, and the known gaps below,
real against simulated (`nflsim/gaps.py`).

The real and simulated play-by-play share one event format (`nflsim/log.py`). It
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

Box scores against the current play-by-play simulator (`ffsim.pbp`). The same
2025–26 games were each replayed four times; 902 real team-games:

| Per team per game | Real | Old engine | New engine | After 1b steps 1–3 | After step 4 | After step 4b | After step 5 |
|-------------------|-----:|-----------:|-----------:|-------------------:|-------------:|--------------:|-------------:|
| Classifier AUC (real vs real: 0.48) | – | 0.61 | 0.63 | 0.61 | 0.61 | 0.60 | 0.58 |
| Points | 22.8 | 22.3 | 22.4 | 22.1 | 22.3 | 22.5 | 22.3 |
| Plays | 60.7 | 61.3 | 62.6 | 61.7 | 61.8 | 62.0 | 61.9 |
| Dropbacks | 36.5 | 37.0 | 37.9 | 37.4 | 37.4 | 37.7 | 37.5 |
| Completion rate | 64.6% | 64.1% | 62.9% | 63.3% | 63.2% | 63.1% | 63.3% |
| Yards per pass attempt | 7.18 | 7.08 | 6.86 | 6.92 | 6.88 | 6.89 | 6.90 |
| Interceptions | 0.72 | 0.78 | 0.88 | 0.83 | 0.85 | 0.84 | 0.84 |
| Sacks | 2.39 | 2.48 | 2.70 | 2.64 | 2.66 | 2.63 | 2.66 |
| Punts | 3.66 | 4.05 | 4.20 | 4.05 | 4.07 | 4.14 | 4.14 |
| Rushing yards | 116 | 118 | 117 | 117 | 117 | 117 | 117 |
| Game total points, sd | 14.0 | 13.8 | 13.6 | 14.1 | 14.1 | 14.0 | 13.6 |
| Winning margin, sd | 14.0 | 13.5 | 14.5 | 14.3 | 14.2 | 14.3 | 14.5 |

The new engine's box scores are as realistic as the old engine's, and it also
produces a full play-by-play the old engine cannot: the game clock and play clock,
timeouts, the two-minute warning, hurry-up, spikes, kneel-downs and overtime rules.
It is not yet better on box scores. It still runs a play more per team than real
games, and its offences complete fewer passes and take more sacks and interceptions:
the handicap that matches the betting lines (gap 1 below). The handicap is −0.10
(−0.11 at first). Steps 4, 4b and 5 left the box scores where they were; this
box-score AUC moves by about 0.03 between runs (one step-4 run gave 0.57). The spread of
game totals moves too: in `check`, two step-4b versions that differ only in the last
seconds of a half gave 13.4 and 14.0. Over 7,200 replayed games each, step 5 averages
13.6 and step 4b 13.8. And the real spread itself differs between seasons: 13.6 in
2021–24, 14.0 in 2025–26.

The engine plays 2,000 games in about 4.6 seconds on one thread (5.9 measured after
step 4, 4.8 before it; timings move by about half a second between runs).

## What the engine does now

- **Clock.** Each play's duration from snap to whistle depends on the play type and
  yards, fitted from plays that ended with the clock stopped. Time between plays is
  drawn from real snaps in the same situation: whether the clock was running,
  stopped or restarting after the ball went out of bounds; six windows of the game;
  five score groups; and whether the offence hurried to the line (no-huddle) or
  huddled. Recent seasons only. The time before a spike comes from real spikes. The
  time that runs before a timeout comes from real timeouts called by the same side in
  the same window (the last 30 seconds of each half apart: there a timeout comes about
  a second after the play). Near the end of the first and third quarters the offence
  snaps again only as often as real offences do with that many seconds left; otherwise
  it lets the quarter run out. In the last 30 seconds of each half, an offence that
  neither calls a timeout nor spikes snaps again as often as real offences do in the
  same situation. Field position matters most: before the half, inside the opponent's
  35 four times in five, from its own 30 or deeper hardly ever. A hurried snap or a
  spike then gets off before time runs out. The engine has
  the two-minute warning, the out-of-bounds rule inside the last two minutes of the
  first half and the last five of the second, and full play-clock runoff after a
  kneel-down.
- **Decisions.** All fitted to real games: pass or run (with its own terms for the
  last two minutes of each half, for the margin in scores in the last five minutes,
  and for an offence backed up inside its own 5 or its own 2); fourth down (punt,
  field goal or go: one boosted model on the same inputs as the clock decisions, so
  late in a game the choice turns on the score and the clock together); field-goal
  accuracy; going for two. When a play ends, the defence may call a timeout.
  Otherwise the offence makes one choice,
  fitted to real snaps: huddle, hurry to the line, spike, or call a timeout. This
  sets no-huddle use at every score, not only late. The defence's timeout, the
  offence's choice, the kneel-down and the last-second field goal all know whether
  the offence could kneel out the clock whatever the defence does with its timeouts,
  and whether it just knelt. The defence's timeout and the offence's choice are also
  fitted on plays after which a half ran out, so they do not assume that another snap
  always follows.
  Kneel-downs, including the victory formation when the clock can be run out; a
  defence two scores down lets it run. Last-second field goals on early downs. The
  boosted models are 60 rounds of 31 leaves: as accurate on later seasons as 120 of
  15, and quicker to ask after every play.
- **Outcomes.** Play results are real plays drawn from 168 situations (play type ×
  down × distance × field zone). The field zones mirror each other: 1–5, 6–10, 11–20
  and 21–50 yards from either goal line. This covers yards, completions, sacks,
  scrambles, turnovers, touchdowns, penalties and out-of-bounds. In the last two
  minutes of the first half and the last five of the fourth quarter they come from
  real plays in the
  same situation at the same point in the game and score: before the half, the offence
  ahead or not; at the end of the game, ahead, down 0–16 or down 17 or more. A late
  situation with fewer than 60 real plays draws from the same situation at other
  times. Punts, kickoffs (under the
  current kickoff rules) and penalties are drawn from their own real pools.
- **Team strength.** A team's edge is set from the spread and total. It draws a
  second play and keeps the better one (or the worse one) in proportion to that edge.
  Each team also gets its own pass lean and pace from the season so far.
- **Overtime.** The current rules: a 10-minute period with two timeouts each in the
  regular season, 15-minute periods in the playoffs. Both teams get the ball, and a
  defensive score on the first possession wins.

## Known gaps, biggest first

Measured by `check`, which prints all of these, on the 2025–26 replays (each game
twice, averaged over two seeds) against the real games. Figures are per game, real
first.

1. **Too many plays:** 121.3 against 123.8 (rush and pass plays in regulation: 120.5
   against 123.0), 21.0 drives against 22.1, 7.3 punts against 8.2. Steps 1–3 of
   phase 1b took away 40% of the extra plays; steps 4, 4b and 5 left the count where it
   was. Step 4b added 0.15 punts: its fourth-down model calls as offences did over
   2021–26, and 2025–26 offences go for it more often in midfield (27% of fourth downs
   between the 45s against 24% in 2021–24). Weighting recent seasons in the fit did not
   predict 2025–26 better. The pace at normal tempo is right. Most of the rest comes
   from weaker offences. To score the points the betting lines imply, the offences are
   handicapped: average quality −0.10. The handicap adds incompletions (64.0% completed
   against 65.3% in the first three quarters of close games), interceptions and sacks.
   Those stop the clock or end drives early, so the handicap feeds the extra plays.
   Extra safeties no longer add to it: step 5 brought them from 0.14 a game to 0.05
   (real 0.04).
2. **The end of each half.** Steps 4 and 4b fixed how offences choose between
   huddling, hurrying, spiking and a timeout, how often they pass, what they do on
   fourth down, how late plays turn out, and when they let a half run out. What is
   left:
   - **Games don't tighten late.** Real games are within 8 points 47% of the time
     with 5:00 left and 51% with 2:00 left (2021–24: 49% and 50%); simulated games
     50% and 48%. From 5:00 to 2:00 real games tighten by 2 to 5 points; simulated
     ones loosen by 2. Simulated leaders still run 3.5 plays a game between 5:00 and
     2:00 (real 3.0). After 5:00 they add 2.5 points (real 2.2), trailers 3.2 (real
     3.3–3.6).
   - **Fourth-quarter timeouts.** Defences take each chance to stop the clock at the
     real rate, but the leaders' extra plays give them more chances: 1.25 timeouts
     between 5:00 and 2:00 (real 0.98), leaving 0.74 for the last two minutes (real
     1.05). Offences call 0.47 there (real 0.58). The last snap of a game comes with
     18.5 seconds left (real 22.7).
   - **The last seconds of the first half.** Take first-half drives that start with
     0:45–2:00 left at the offence's own 40 or worse. Real offences score on 35% and
     let the half run out on 14%; simulated ones score on 26% and run out on 20%. In
     the last two minutes of the half offences call 1.52 timeouts (real 1.38) and
     defences 1.12 (real 1.46). The last snap comes with 7.4 seconds left (real 8.4).
   - **Spikes:** 0.27 a game against 0.32.
   - **Timeouts while the clock is stopped** in the last two minutes of each half
     (after an incompletion, icing the kicker, two in a row): 0.71 a game against 0.94,
     and 0.10 against 0.12 right before a field goal.
3. **Carry-over: closed for now.** Consecutive plays in real drives are no more related
   than in the engine: the correlation of yards beyond expectation is +0.001 in both.
   Between the two teams in a game, the engine's scores used to pull apart: total
   points sd 13.6 against 14.0, winning margin sd 14.5 against 14.0. After step 5,
   over 7,200 replayed games, they are 13.6 and 14.2, and the two teams' points
   correlate −0.04: just as in 2021–24 (13.6, 14.2 and −0.04), a little apart from
   2025–26 (14.0, 13.9 and +0.01). All three move between runs: step 5's `check` with
   two seeds gave 13.4, 14.2 and −0.06, step 4b's 14.0, 13.7 and +0.02.

## Plan

### Phase 1b: close the known gaps (next)

Do these in order. Measure each step three ways:

- `check`'s classifier AUCs, now 0.70 for games, 0.60 for drives and 0.63 for plays.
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
   rule already assumed.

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
     step's runs it averages 13.6, against 13.8 for step 4b's code (gap 3).

   Two small differences remain inside the own 5. The engine snaps there a little
   too often, as before the step. And it completes 58% of passes there: the
   2021–24 rate, which dominates the pool, while 2025–26 has 68% on only 208 passes.
6. **Recalibrate team strength.** Re-run the QualityMap. The handicap should move
   toward zero. If the engine still scores too much at neutral quality, weight the
   play pools toward recent seasons. Targets per team per game:
   - 60.7 plays
   - 3.66 punts
   - 64.6% completions
   - 2.39 sacks
   - 0.72 interceptions

   Small.
7. **Game conditions.** After step 5 this gap is still closed (gap 3). Check it
   again after step 6. If total points sd falls below real and margin sd rises above it,
   add a per-game factor that moves both offences together. Size it so the two teams'
   points are uncorrelated, as in real games. Plays within a drive stay independent.
   Small.

Steps 1–3 came first because they fix how the data are read and how the clock runs.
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
