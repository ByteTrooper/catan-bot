# I trained a Catan bot on one CPU. Imitation got it to 92%. Search is what made it good.

I play a lot of Catan, mostly on Colonist, and I wanted to know how far a bot could get
without a GPU, without a cluster, and without touching Colonist itself. Everything below ran
on one vCPU with 1 GB of RAM against Catanatron, the open-source Catan simulator. Every
number is a measured result from games this code played, not an estimate.

## The numbers

Four-player games, seats rotated so no bot gets the first-seat advantage.

| bot | vs 3 random bots | with AlphaBeta at the table |
| --- | --- | --- |
| random | 25% | 0% |
| WeightedRandom (built in) | 46% | not run |
| AlphaBeta depth 2 (the strongest fast built-in) | 100% (200 games) | wins 64% of the games it plays |
| my clone, imitation only | 92.5% (200 games) | 10.6% (50 of 472) |
| my clone + one ply of search | 100% (200 games) | 35.8% (69 of 193) |
| the same with 8 candidates instead of 4 | 100% (200 games) | 36.3% (33 of 91) |

And the imitation number on its own: copying AlphaBeta's moves on games the net had never
seen went from 55.3% to 87.4% after one round of DAgger.

## What I actually built

Three pieces, in the order I built them.

**A harness.** Play N games between named bots, rotate seats, count wins. AlphaBeta at depth
2 wins 100% of 200 four-player games against three random bots and takes 2.3 seconds per
game. Random bots do 43 games a second. That gap is the whole cost structure of this project:
thinking is 100x more expensive than rolling dice.

**A clone.** Behaviour cloning: let AlphaBeta play, record the board state and the move it
chose, train a small network to predict that move. 371 AlphaBeta games gave 20,519 labelled
decisions in 22 minutes of play. The net is 1002 numbers in, 256 hidden, 370 moves out, and
training it takes seconds, not hours.

The first version was a trap. Training accuracy 87%, accuracy on a held-out set of expert
games 55%. It had memorised what the expert does on boards it had seen and was guessing on
boards it had not. So I ran DAgger: let the clone play, have AlphaBeta label the states the
clone's own mistakes put it in, retrain on the union. 46 games of play, 4,976 labelled states,
205 seconds of labelling, 10 seconds of retraining. Held-out imitation accuracy went from
55.3% to 87.4%, essentially its training accuracy. That is a real fix and it took one round.

**Search.** The clone alone won 10.6% of four-player games that had AlphaBeta in them. So I
put a cheap search on top: the clone proposes its top four moves, each is played out on a
copy of the game, Catanatron's value function scores the resulting position, and the best
score wins. No training, about forty lines. That took the same table from 10.6% to 35.8%, and
took the three-random-bot table to 200 wins out of 200.

## The part worth writing down

Imitation accuracy is not playing strength.

My clone matched the expert's move seven times in eight on games it had never seen, and its
win rate against that same expert moved from 8.2% to 10.6%. With 207 games on one side and
472 on the other, the difference is +2.4 points with a 95% interval of -2.3 to +7.0. That is
not a result, it is noise, and proving a two-point difference honestly would have cost about
2,460 games per side, 3.1 hours of play on this CPU. I did not spend it, because the answer
would have been "yes, slightly".

The reason is structural. A game is not decided by the average move. It is decided by the
handful of moves where the players differ, and the mistakes the clone still makes are exactly
the ones the expert never makes and so never taught it to recover from. Matching 87% of
expert moves leaves the 13% that lose games.

Search closed part of that gap for almost nothing, because search does not need to be taught
what a good position looks like, it just needs a way to score one. One ply over four
candidate moves, with a hand-written value function, was worth three times the win rate
against the same opponent. The compute that would have gone into proving a two-point
imitation difference went into search instead, and search returned a twenty-five point one.

Against AlphaBeta my bot still loses about two games in three. AlphaBeta plans two moves
ahead with pruning. Mine looks one move ahead over four candidates. That gap is the next
thing to attack, not the network.

## What it cost

- 371 expert games: 22 minutes
- DAgger round (46 games, 4,976 labelled states): 3.5 minutes of play, 10 seconds of training
- Training the net: seconds per run
- 400 games against a table with AlphaBeta in it: 16 minutes
- 400 games against random bots: 12 seconds

No GPU, no paid tier, no cloud. The expensive thing in Catan is not the neural network. It is
the search.

## What I would do next

- Two plies instead of one. Widening the candidate set from 4 to 8 did not help (36.3% against
  AlphaBeta, indistinguishable from 35.8% at k=4), so the next gain has to come from depth.
- Use the search bot as the expert for a second DAgger round, since it beats the clone.
- Keep everything offline. Colonist's terms do not allow bots on their site, and losing the
  account is not worth a demo.

I have the harness, every raw win count and the collected game data saved, and the whole thing
reruns on a laptop. Ask and I will send it over.
