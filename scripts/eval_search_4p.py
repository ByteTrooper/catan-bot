#!/usr/bin/env python3
"""Evaluate clone + 1-ply value search in 4-player games, seats rotated.

    python3 scripts/eval_search_4p.py --model models/bc_4p_dagger.npz --top-k 4 --specs L,AB,R,R --budget 90
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from catanatron import Game
from catanatron.models.map import build_map
from catanatron.models.player import Color
from catanatron.players import register_builtins
from catanatron.registry import REGISTRY
from catanbot.bc import PolicyNet
from catanbot.policy import SearchPolicyPlayer
register_builtins()
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--top-k", type=int, default=4)
ap.add_argument("--specs", default="L,AB,R,R")
ap.add_argument("--games", type=int, default=100)
ap.add_argument("--budget", type=float, default=90.0)
ap.add_argument("--vps", type=int, default=10)
ap.add_argument("--out", default=None)
a = ap.parse_args()
net = PolicyNet.load(a.model)
specs = [s.strip() for s in a.specs.split(",")]
colors = list(Color)[:len(specs)]
wins = {s: 0 for s in specs}; played = unfinished = turns = 0
started = time.time()
while played < a.games and time.time() - started < a.budget:
    k = played % len(specs)
    order = list(range(len(specs)))[k:] + list(range(len(specs)))[:k]
    seated = []
    for j, c in zip(order, colors):
        s = specs[j]
        seated.append(SearchPolicyPlayer(c, net, top_k=a.top_k) if s == "L" else REGISTRY.build(s, c))
    g = Game(seated, vps_to_win=a.vps, catan_map=build_map("BASE", "official_spiral")); g.play()
    played += 1; turns += g.state.num_turns
    w = g.winning_color()
    if w is None: unfinished += 1
    else:
        seat = [p.color for p in seated].index(w); wins[specs[order[seat]]] += 1
el = time.time() - started
decided = played - unfinished
res = {"model": a.model, "top_k": a.top_k, "specs": specs, "games": played,
       "unfinished": unfinished, "wins": wins,
       "win_rate_L": round(wins["L"] / decided, 4) if decided else None,
       "seconds": round(el, 1), "games_per_sec": round(played / el, 3),
       "avg_turns": round(turns / played, 1) if played else None}
print(json.dumps(res))
if a.out:
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a") as f: f.write(json.dumps(res) + "\n")
