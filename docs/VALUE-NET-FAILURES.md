# Three ways a value net failed here, and the harness problem found on the way

Everything below was measured on one vCPU (AMD EPYC 9655, 1.95 GB RAM, numpy only),
against Catanatron, four-player BASE map, 10 VP, seats rotated, nothing touching
Colonist.io. The bot under test is a behaviour clone of AlphaBeta with a search on
top; the control is the same clone with one ply of search and Catanatron's hand
heuristic (`base_fn`) at the leaves.

**Which table these numbers are on.** Everything here is a four-player table of one
`AlphaBetaPlayer` seat and two random bots (`AB,R,R`), seats rotated. Benchmarks against
three AlphaBeta seats, such as TSVRN9/settlers_of_catan_rl's 93.9% over 1,000 games, are a
much harder table and are not comparable: three AlphaBeta opponents leave the learner far
less room than one does. This repo's bot would score well below its one-AlphaBeta figures
there. The two-AlphaBeta control we ran (2 of 14 games each, one ply and two plies) points
the same way.

The goal of the exercise was the recipe both open-source leaders on this benchmark
use: keep the search, replace the leaf heuristic with a learned P(win). It did not
work at this data scale. Each attempt, its number, its interval, and why it failed.

## 1. Outcome labels

**Tried.** 224 games of the base_fn search bot against three AlphaBeta seats, every
decision recorded from all four seats, labelled with whether that seat won the game
(38.7k rows). Features: the 1002-dim Catanatron observation with the TILE and PORT
one-hots zeroed (they fingerprint the map), plus per-seat production summaries.
MLP 1044-256-1, 16 rows per game, held out by game.

**Number.** Held-out log-loss 0.482 against 0.654 for predicting the base rate;
ranking AUC 0.83.

**In the game.** 0 wins in 30 games at depth 1, 2 wins in 24 at depth 2, against a
control of 32.5% (65/200, 95% CI 26.4-39.3). Intervals that wide still exclude
anything near the control.

**Why.** The net scores sibling candidates within 0.01-0.02 of each other, so the
search's argmax is noise. On one opening decision four settlement placements scored
0.129, 0.133, 0.130, 0.140. base_fn separates them because it scores the production
the placement actually buys. A game is decided by one or two points of win
probability per move, and one outcome bit per game cannot resolve that.

## 2. Extra features

**Tried.** The same labels, with the features that make siblings distinguishable:
per-seat production per resource, reachable production at 0 and 1 roads, production
sum and variety, buildable nodes, turn number, current player (1044 dims, 0.3 ms per
call). 237 games, 36k rows.

**Number.** Held-out log-loss 0.569 against 0.663 for the base rate; AUC 0.82.
Pre-arm gate over 143 real decisions: median spread across four candidates 0.022,
45% of decisions below 0.02 spread, 31% agreement with base_fn's choice.

**Verdict.** Failed the gate (median spread > 0.03, flat share < 0.3). No evaluation
arm was spent on it.

**Why.** The features were not the binding constraint. The label was: with one
outcome bit per game the net learns "who is winning", not "which of these four moves
is better", and the two are different functions.

## 3. Sibling labels

**Tried.** The fix both leaders use. For each sampled decision, take the search's top
four candidates and play each one out to the end with the fast clone policy as all
four seats; label the child with whether our seat won that rollout; use the same dice
seed for all four children of a decision (common random numbers). 565 decisions,
3,358 labelled children, 3 rollouts per child.

**Number.** One rollout per child was too noisy: 62% of decisions came out with all
four children identical. Three rollouts per child cut that to 42.5% with a mean
sibling spread of 0.26. Pointwise training on those labels: 2 wins in 31 games.
Pairwise (sibling-ranking) loss instead: 59% of held-out sibling pairs ordered
correctly, gate median spread 0.025, 41% of decisions flat.

**Verdict.** Still below the gate, and the arm that was run lost badly.

**Why.** 59% pair accuracy is the honest measure of how much signal there is, and at
3,358 labelled children it is not enough. The sibling signal is real but small, and
the net's error is still larger than the difference it needs to detect.

## The failure that explains all three: the search exploits a correlate

This is the most instructive measurement in this document. The net was asked to
score two moves from one position at turn 46, with the resources for a city in hand:

| move | net (sibling labels) | base_fn |
| --- | --- | --- |
| BUILD_CITY | 0.526 | 1.2e15 |
| END_TURN | **0.600** | 0.9e15 |

The net prefers passing by 7.4 points of win probability; base_fn has the order the
right way round. Over a whole game that net-valued bot rolled and ended its turn 32
times, built 5 roads and 2 settlements, never a city, and lost.

The mechanism is general, not a bug in this net. The net has learned that cards in
hand and production correlate with winning, because on the states it was trained on
they do. A search maximizes whatever the value function says, so it does the one
thing that keeps the correlate high and the game unwon: it hoards. A weak value
function does not merely play weakly, it plays *against* the objective, and the
weaker the value function relative to the signal the more reliably it does so. This
is why both leaders train on the search's own values (TurtleLions: a blend of game
result and search value) or on rollouts from a player at least as strong as the
student (TSVRN9: depth-2 self-play rollout labels), and why TSVRN9's outcome-only
rounds regressed (-2.4, -4.6, -1.35 over three rounds).

## Data scale, stated plainly

TSVRN9 generates 4,000 games per round at 1.47 games/s on 32 arenas with a Rust
engine and an NPU; their accepted recipe is rollout labels from a depth-2 player,
and their label-volume sweep found 100k labels as good as 900k. This box generates
0.35 games/s against three AlphaBeta, so their per-round data is about three hours
here, and rollout labels from a depth-2 player are another multiple on top. The
honest answer to "can we match 93.9% on one vCPU" is no: not because the method is
unknown, but because the method's input is data at a rate this machine cannot
produce. What is reachable here is the search-and-heuristic part of the ladder,
which is where the 10.6% -> 35.8% came from, plus careful measurement.

## The harness is not bit-reproducible

Found while comparing arms, and it affects anyone benchmarking on Catanatron.

**Evidence 1.** Two runs of the same arm, same code, same specs, same seed base
(20261227), 69 games in common: 68 of them had a different winner or length. One
game in 69 was identical.

**Evidence 2.** Two blocked runs of the *same* bot came out 32.5% (65/200, 95% CI
26.4-39.3) and 44.9% (31/69, 95% CI 33.8-56.6) - 12.4 points apart, wider than
either binomial interval.

**Evidence 3.** The nondeterminism is in the engine, not in our search: four
`RandomPlayer` seats with `Game(seed=11)` produce different winners, lengths and
action traces in two processes.

**Evidence 4.** `hash(Color.BLUE)` and `hash(ActionType.ROLL)` are identical across
processes with `PYTHONHASHSEED=0`, but `hash(Action(Color.BLUE, ActionType.ROLL,
None))` is not (-2657549236902484694 vs -3792359796679126857), and the action's hash
equals the hash of its field tuple in each process. So sets of actions iterate in a
process-dependent order, and any code path that turns such a set into a list and
picks from it - `RandomPlayer` among them - produces a different game each process.

**Minimal reproduction** (`scripts/repro_check.py`):

```
python3 scripts/repro_check.py --lineup R,R,R,R --games 2
python3 scripts/repro_check.py --lineup R,R,R,R --games 2
```

Two processes, fixed seeds, different games.

**What we do about it.** Arms are interleaved, not blocked: game i is played for arm
A and then for arm B in the same process, so a drift in process state cannot land on
one arm. Intervals are read at roughly double the binomial width when comparing
blocked runs. `PYTHONHASHSEED=0` is set at process start, and the global random
module is seeded per game, which is necessary but not sufficient.

## Reproduce

```
python3 scripts/gen_value_data.py --specs s1:models/bc_4p_dagger.npz:4,AB,R,R \
    --games 250 --budget 100 --out data/value/v1
python3 scripts/train_value_net.py --data data/value/v1 --out models/value_v1.npz \
    --per-game 32 --epochs 2
python3 scripts/gate_value_net.py --model models/value_v1.npz --games 4
python3 scripts/gen_sibling_data.py --games 300 --sample-p 0.3 \
    --rollouts-per-child 3 --out data/sib/v2
python3 scripts/train_pairwise.py --data data/sib/v2 --out models/value_sib2_pair.npz
python3 scripts/arena.py --arm s2 --specs s2:models/bc_4p_dagger.npz:4,AB,R,R \
    --arm-b s1 --specs-b s1:models/bc_4p_dagger.npz:4,AB,R,R --games 200 \
    --out results/arena/ab_s2.jsonl --out-b results/arena/ab_s1.jsonl
```

## What did work in the same session: depth

This document is about three failures, and the session also produced the one lever that
paid, so it would be wrong to read the whole thing as a wash.

The search in this repo took the clone's top four candidates and scored each one after a
single move (`base_fn` at the leaf). Adding one more ply - each candidate, then the next
seat's best reply from its own top four, minimax over seats, same leaf function - moved the
benchmark table from 31.4% to 37.9%:

| bot | games | wins | win rate | 95% CI |
| --- | --- | --- | --- | --- |
| clone + 1-ply search, k=4 (control) | 1,000 | 314 | 31.4% | 28.6-34.3 |
| clone + 2-ply search, k=4 | 1,000 | 379 | 37.9% | 34.9-41.0 |

Interleaved game by game in one process, paired difference +6.5 points (95% CI +3.1 to
+9.9), McNemar exact p = 0.0002. A second design agrees: 400 games with both bots seated at
the same table (depth 2, depth 1, one AlphaBeta, one random, seats rotated) gave 28.8%
against 20.0%, +8.8 points (95% CI +2.0 to +15.5, p = 0.0147). Depth 2 costs almost nothing
in wall clock against AlphaBeta, 0.33 games/s against 0.35, because AlphaBeta's own search
dominates the time.

So the two levers behave differently, and the difference is the point:

- **Width stopped paying.** k=4 to k=8 moved 35.8% to 36.3% (95% CI overlapping heavily,
  69/193 and 33/91).
- **Depth did not.** One more ply is worth about six to nine points on the same table.

The value net stays parked. Its failure was not the idea - both open-source leaders on this
benchmark use exactly that recipe - it was the data: at 0.35 games/s against AlphaBeta, one
round of their generation is three hours here, and a net trained on a tenth of it learns the
correlates of winning rather than the difference between two moves, which a search then
exploits by hoarding. With a GPU or a free tier the net is the next thing to try; on one
vCPU the honest order was search depth first, and it turned out to be enough to move the
number.
