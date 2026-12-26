#!/usr/bin/env python3
"""Evaluate a learned policy in a real N-player game, seats rotated.

    python3 scripts/eval_4p.py --model models/bc_4p_v1.npz --specs L,AB,R,R --games 150 --budget 100
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from catanatron import Game
from catanatron.models.map import build_map
from catanatron.models.player import Color, RandomPlayer
from catanatron.players import register_builtins
from catanatron.registry import REGISTRY
from catanbot.bc import PolicyNet
from catanbot.policy import PolicyPlayer

register_builtins()
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--specs", default="L,AB,R,R", help="L = learned policy")
ap.add_argument("--games", type=int, default=100)
ap.add_argument("--budget", type=float, default=100.0)
ap.add_argument("--map", default="BASE")
ap.add_argument("--vps", type=int, default=10)
ap.add_argument("--out", default=None)
a = ap.parse_args()

net = PolicyNet.load(a.model)
specs = [s.strip() for s in a.specs.split(",")]
if "L" not in specs:
    raise SystemExit("specs must include L")
colors = list(Color)[:len(specs)]
wins = {s: 0 for s in specs}
played = unfinished = 0
turns = 0
started = time.time()
while played < a.games and time.time() - started < a.budget:
    k = played % len(specs)
    order = list(range(len(specs)))[k:] + list(range(len(specs)))[:k]
    seated = []
    for j, c in zip(order, colors):
        s = specs[j]
        seated.append(PolicyPlayer(c, net, a.map) if s == "L" else REGISTRY.build(s, c))
    game = Game(seated, vps_to_win=a.vps, catan_map=build_map(a.map, "official_spiral"))
    game.play()
    played += 1
    turns += game.state.num_turns
    w = game.winning_color()
    if w is None:
        unfinished += 1
    else:
        seat = [p.color for p in seated].index(w)
        wins[specs[order[seat]]] += 1
elapsed = time.time() - started
decided = played - unfinished
res = {"specs": specs, "games": played, "unfinished": unfinished, "wins": wins,
       "win_rate_L": round(wins["L"] / decided, 4) if decided else None,
       "seconds": round(elapsed, 1), "games_per_sec": round(played / elapsed, 3),
       "avg_turns": round(turns / played, 1) if played else None,
       "model": a.model}
print(json.dumps(res, indent=2))
if a.out:
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")
