# catanbot

[![tests](https://github.com/ByteTrooper/catan-bot/actions/workflows/tests.yml/badge.svg)](https://github.com/ByteTrooper/catan-bot/actions/workflows/tests.yml)

Offline Catan bot experiments on [Catanatron](https://github.com/bcollazo/catanatron), the
open-source simulator. Nothing here talks to Colonist.io or any live game server: every
number below comes from games this repo played against itself on one CPU.

Two things live here:

- `catanbot/harness.py` - play N games between named Catanatron bots, rotating seats so a
  win rate is not a first-seat artefact.
- `catanbot/bc.py` - behaviour cloning: record AlphaBeta's own decisions in the Catanatron
  gym environment, train a small numpy MLP to copy them, evaluate the copy.

## Machine

One vCPU, 1 GB RAM, no GPU. Every timing below is from that box.

## Install

`pip install catanatron` is not enough. The published package (3.2.1) ships only Random,
WeightedRandom and VictoryPoint; AlphaBeta, MCTS, ValueFunction and GreedyPlayouts exist
only in the git repo. Master declares `requires-python >=3.11` but runs on 3.10:

```
git clone --depth 1 https://github.com/bcollazo/catanatron.git
pip install --no-deps --ignore-requires-python -e ./catanatron
pip install networkx click rich numpy gymnasium==0.29.1
```

The gym env id in the repo README (`catanatron.gym/Catanatron-v0`) is stale; the registered
id is `catanatron/Catanatron-v0`.

## What these tables are measured on

Numbers in this README that say "with AlphaBeta at the table" are measured on a **four-player
table of one AlphaBetaPlayer seat and two random bots** (specs `AB,R,R`), seats rotated, with one
exception: the second depth design in the search section, 400 games with depth 2 and depth 1 at the
same table alongside one AlphaBeta and one random. None of these is a three-AlphaBeta table.

That matters when comparing with other Catan work. `TSVRN9/settlers_of_catan_rl` reports
93.9% [92.2, 95.2] over 1,000 games against **three** AlphaBeta seats, which is a much
harder table: three AlphaBeta opponents split the strong play three ways and leave the
learner far less room than one does. Those numbers and ours are not comparable, and this
bot would score well below its one-AlphaBeta figures on their table. The same applies to
`TurtleLions/catan-rl` (76.6% at four players against three AlphaBeta).

Measured, so the gap is not left to the imagination: with two AlphaBeta seats and one
random bot, this repo's clone wins about 14% (2 of 14 games each for the one-ply and
two-ply versions, too small a sample to publish, recorded only to show the direction).

## Benchmarks: built-in bots, 4 players, BASE map, 10 VP, seats rotated

| match | games | win rate | speed |
| --- | --- | --- | --- |
| Random vs 3 Random | 2,000 | 25% each (1 unfinished) | 42.7 games/s |
| WeightedRandom vs 3 Random | 688 | 46.1% | 48 games/s |
| ValueFunction vs 3 Random | 171 | 100% | 7.0 games/s |
| AlphaBeta (depth 2) vs 3 Random | 200 | 100% | 0.44 games/s (2.28 s/game) |

Heads-up (2 players), seats rotated:

| match | games | win rate | speed |
| --- | --- | --- | --- |
| AlphaBeta vs Random | 400 | 100% | 1.46 games/s (0.69 s/game) |

## The gym environment, measured

`catanatron/Catanatron-v0`, 1v1 against Random, 614-dim vector observation, 332 discrete
actions, ~107 decisions per game for a competent policy:

- random policy: 9,536 env steps/s, 20.6 games/s (random games run to the turn limit, so
  they are long), win rate 47.5% over 200 games
- the learned policy below: 7,875 env steps/s, 36.7 games/s
- with AlphaBeta as the opponent: 91 env steps/s, 0.88 games/s

## Learning run v1: behaviour cloning from AlphaBeta

| stage | cost |
| --- | --- |
| collect 60 AlphaBeta games (6,517 labelled decisions) | 55 s |
| train MLP 614-256-332, 12 epochs | 1 s |
| imitation accuracy on the training decisions | 92.3% |
| evaluate 400 games vs Random | 11 s |

Result, 1v1 against Random:

| policy | win rate | games |
| --- | --- | --- |
| random policy (control) | 47.5% | 200 |
| behaviour clone v1 | **97.75%** | 400 |
| AlphaBeta (teacher) | 100% | 400 |

Against its teacher, the clone wins 7.5% (3/40, 95% CI 2.6-19.9%). It copies the teacher's single
moves 92% of the time and still loses to it: small per-decision errors compound over a game, and
the clone never sees the states its own mistakes create.

Caveat on the env numbers: the env always seats the learner as p0 (BLUE, first seat), so
those win rates are not seat-rotated. The random control at 47.5% shows the seat itself is
worth almost nothing, so 97.75% is skill, not seating.


## Learning run v2: 4-player, 371 AlphaBeta games

The gym env is 1v1 only and always seats the learner first, so the 4-player work uses
`catanbot/policy.py`: the net as a plain `Player`, same features (1002-dim for 4 players),
same action-space integers (370 for 4 players), any seat.

Data: 371 AlphaBeta games against 3 random bots, rotating AlphaBeta's seat, 20,519 labelled
decisions, 1,300 s of play (0.44 games/s). AlphaBeta won all 371 of those games.

| model | hidden | epochs | train acc | holdout acc | 4p vs 3 random | 4p with AlphaBeta |
| --- | --- | --- | --- | --- | --- | --- |
| bc_4p_v1 | 256 | 15 | 87.3% | 55.3% | 92.5% (185/200) | 7.6% (8/105, 95% CI 2.5-12.7%) |
| bc_4p_v2 | 384 | 45 | 98.7% | 54.8% | 91.5% (183/200) | not run |

What got worse, and what it means:

- Holdout accuracy is 55%, not the 87% training number. The net memorises expert moves on
  states it has seen; on unseen boards it guesses the expert's move about half the time.
- More capacity and 3x the epochs pushed training accuracy to 98.7% and made the game
  result slightly worse (91.5% vs 92.5%). Fitting the expert harder is not the lever here.
- With AlphaBeta at the table the clone wins about 1 game in 13. AlphaBeta wins 100% of the
  same games. The clone plays a competent game against random opponents and is outclassed
  by search.

Next lever is DAgger, not capacity: let the clone play, have AlphaBeta label the states the
clone's own mistakes create, and retrain on the union. `scripts/dagger.py` does that round, and the
round has been run; the numbers are in the DAgger section below.


## DAgger round

`scripts/dagger.py` plays the clone (random opponents), asks AlphaBeta what it would do at
each of the clone's own decisions, and writes the same chunk format. 46 games, 4,976
labelled states, 205 s of play (AlphaBeta labelling runs at ~47 ms per state). Retrained on
the union: 21,034 samples, 15 epochs, under 10 s.

| model | data | train acc | expert holdout acc | 4p with AlphaBeta |
| --- | --- | --- | --- | --- |
| bc_4p_v1 | 371 expert games | 87.3% | 55.3% | 7.6% (8/105) |
| bc_4p_dagger | expert + 46 DAgger games | 87.0% | **87.4%** | **9.5% (38/400, 95% CI 6.6-12.4%)** |

The imitation number is the clear win: on a held-out expert chunk the clone had never seen,
accuracy goes from 55.3% to 87.4% for 205 s of extra play and 10 s of training. The game
result moves the same direction but less convincingly - 7.6% to 9.5% - and the two intervals
still overlap, so the direction is established and the size is not. AlphaBeta wins the other
362 of those 400 games.


## Draft of the write-up (numbers only, no conclusions beyond the data)

Four numbers, all measured on one CPU, all on the Catanatron simulator, nothing touching
Colonist.io:

- AlphaBeta, the strongest fast built-in bot, wins **100%** of 200 four-player games against
  three random bots.
- A net trained to copy AlphaBeta wins **92.5%** of 200 four-player games against three
  random bots (185 wins).
- The same net, at a table where AlphaBeta is one of the other three seats, wins **10.6%**
  (50 of 472 games). AlphaBeta wins the other 422; the two random seats win none.
- Copying AlphaBeta's moves on expert games the net had never seen went from **55.3%** to
  **87.4%** after one DAgger round (46 games of self-play, 4,976 states labelled by
  AlphaBeta, 205 s of play, 10 s of retraining).

What DAgger fixed: the net's behaviour on the states its own mistakes create. Before the
round it had only ever seen states a perfect player produces, so once it drifted it was
guessing. After the round it imitates the expert on unseen games almost as well as on its
training set: 87.4% against 87.0% training accuracy.

What DAgger did not fix: the result against the bot it copied. Before the round, 8.2%
(17/207, 95% CI 4.5-12.0%). After it, 10.6% (50/472, 95% CI 7.8-13.4%). The difference is
+2.4 points with a 95% interval of -2.3 to +7.0 (z = 1.0): not established. Separating a gap
that size would need about 2,460 games per arm, 1.55 hours of play per arm at 0.44 games/s,
3.1 hours in total on this CPU.

The plain sentence: imitation accuracy is not playing strength. A net went from guessing the
expert's move half the time to matching it seven times in eight, and its win rate against
that same expert moved two points, inside the noise. The errors that remain are the ones the
expert never makes and never has to recover from, and a game is decided by those, not by the
average action.


## Search on top of the clone

`SearchPolicyPlayer` (in `catanbot/policy.py`): the clone proposes its top-k moves for the
current state, each candidate is executed on a copy of the game, Catanatron's value function
scores the resulting position, and the best is played. No training at all - the clone
supplies the candidate set, the value function supplies the judgement.

4-player, seats rotated:

| bot | vs 3 random | with AlphaBeta at the table | speed |
| --- | --- | --- | --- |
| clone alone (top_k = 1) | 92.0% (184/200) | 10.6% (50/472) | 18.6 games/s vs random, 0.44 vs AlphaBeta |
| clone + 1-ply search, k = 4 | **100%** (200/200) | **35.8% (69/193, 95% CI 29.0-42.5%)** | 11.2 games/s vs random, 0.34-0.39 vs AlphaBeta |
| clone + 1-ply search, k = 8 | 100% (200/200) | 36.3% (33/91, 95% CI 26.4-46.1%) | 8.6 games/s vs random, 0.30 vs AlphaBeta |
| clone + 2-ply search, k = 4 | not run | **37.9% (379/1,000, 95% CI 34.9-41.0%)** | 0.33 games/s |
| AlphaBeta | 100% (200/200) | wins the other 124 of those 193 | 0.44 games/s |

Search moved the number that imitation could not: from 10.6% to 35.8% against a table with
AlphaBeta in it, a gap far outside the noise, for no training and about 40 lines of code.
Widening the candidate set from 4 to 8 showed no measurable gain (36.3% on 91 games against 35.8%
on 193), and the 8-candidate arm is too small to bound a loss either: its 95% interval, 26.4 to
46.1, covers both. Against three random bots the search version is perfect over 200 games.

**Depth is a different story.** Two plies on the same four candidates - our move, then each
other seat's best reply, same value function at the leaves - took the same table from 31.4%
(314/1,000, 95% CI 28.6-34.3) to 37.9% (379/1,000, 95% CI 34.9-41.0): a paired difference of
**+6.5 points, 95% CI +3.1 to +9.9, McNemar exact p = 0.0002**, over 1,000 interleaved games per
arm. A second design, 400 games with both bots seated at the same table (depth 2, depth 1, one
AlphaBeta, one random, seats rotated), gave +8.8 points (95% CI +2.0 to +15.5, p = 0.0147), so
the gain is not an artefact of the two-arm table. Depth 2 costs almost nothing in wall clock
here (0.33 games/s against 0.35) because AlphaBeta's own search dominates the time.

The headline: width stopped paying at four candidates, and depth paid at two plies and not at three.


## What a full learning run would cost here

- AlphaBeta expert games cost 0.44-1.46 games/s, so 10x the data above is ~10 minutes, not
  a problem.
- A PPO/self-play run is the problem: 1e6-1e7 environment steps at a net-based policy's
  ~800-8,000 steps/s is 20 minutes to 3.5 hours per 1e6-1e7 steps, and every evaluation
  against AlphaBeta drops throughput to 91 steps/s.
- Meaningful Catan RL (the published Catanatron experiments) used millions of games with
  GPU self-play. On this CPU that is days, not hours.

So the honest plan is: more expert data, then DAgger-style correction on the clone's own
states, and only then a masked PPO run if a GPU or free tier appears.

## Reproduce

```
python3 tests/test_harness.py
python3 scripts/play_matches.py --players AB,R,R,R --games 100
python3 scripts/train_bc.py --games 60 --epochs 12 --out models/bc_v1.npz
python3 scripts/eval_policy.py --model models/bc_v1.npz --opponent R --games 400
python3 scripts/collect_expert.py --games 60 --budget 100 --out data/expert
python3 scripts/train_v2.py --data data/expert --epochs 15 --out models/bc_4p_v1.npz
python3 scripts/eval_4p.py --model models/bc_4p_v1.npz --specs L,AB,R,R --games 100
```

### Arena, search depth, and the leaf counts that prove it

`scripts/arena.py` plays arms interleaved: game i is played for arm A, then arm B, then arm C
in the same process, with the same seed and seat rotation, because the engine is not
bit-reproducible across processes (see `docs/VALUE-NET-FAILURES.md`). Each finished game is
appended to its own JSONL, so a restart costs only the games in flight. Every line records
`leaves` and `searched`: the number of leaf value-function calls and the number of decisions
the search made in that game, so the depth of an arm can be checked from the results file
rather than taken on trust.

```
python3 scripts/node_counts.py            # leaves per decision at depth 1, 2, 3 on the same positions
python3 scripts/arena.py \
    --arm-a bot:models/bc_4p_dagger.npz:4:1 --arm-b bot:models/bc_4p_dagger.npz:4:2 \
    --arm-c bot:models/bc_4p_dagger.npz:4:3 --table AB,R,R --games 400 \
    --out-a results/arena/d1.jsonl --out-b results/arena/d2.jsonl \
    --out-c results/arena/d3.jsonl --seed-base 20261228
python3 scripts/analyze.py results/arena/d1.jsonl results/arena/d2.jsonl
```

`scripts/node_counts.py` reports 3.67, 13.0 and 33.7 leaf evaluations per decision at depths
1, 2 and 3 on the same six positions (below the 4, 16 and 64 that four candidates times four
replies would give, because most nodes have fewer than four playable actions). `scripts/analyze.py`
reports each arm's win rate with a Wilson interval, the paired difference with a normal and a
bootstrap interval, and an exact McNemar test on the discordant games.

Three plies were tested against two, interleaved, at 400 games a side: depth 3 scored 40.2% against
41.5% for depth 2 (paired -1.2 points, 95% CI -6.5 to +4.0) while evaluating 22.0 leaves per decision
against 9.5, about 2.3 times the search work.

Opening completion was re-tested interleaved on top of depth 2, 400 games a side: 36.2% against 41.2%
for depth 2 alone (paired -5.0 points, 95% CI -11.1 to +1.1), which bounds any gain from it at +1.1
points.

In `results/arena/`, the leaf counts on the first 92 games of each of the two depth arms predate the
instrumentation and are absent from those lines rather than zero; the remaining 308 games in each arm,
and all 400 in the other three, carry both counts.

For a run longer than one shell call allows, `bash scripts/run_chunks.sh <budget-seconds> <arena args>`
restarts the arena in foreground chunks so a killed chunk costs only the games in flight. Run it with
`bash`, because the file is stored without the executable bit.


## Verified

Last run on 27 Dec 2026, against Catanatron master at commit `ecf931181b9a65bb4116a2153fb78c16f1438e00`
(8 Sep 2026), Python 3.10.12 on one vCPU. `tests/test_harness.py` passes, and every command in
Reproduce runs end to end: collection, training, the 1v1 evaluation, and the 4-player evaluation with
the shipped models. The `leaves` and `searched` counts on each arena results line come from the search
at that commit, and `scripts/node_counts.py` reproduces the 3.67, 13.0 and 33.7 leaf counts on it, so a
depth claim can be re-checked against that commit rather than taken on trust. Master moves, so if one of
these breaks, check that commit first.
