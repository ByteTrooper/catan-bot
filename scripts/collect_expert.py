#!/usr/bin/env python3
"""Collect AlphaBeta decisions in 4-player games as (observation, action, mask) rows.

Resumable: each call plays for --budget seconds and writes one chunk file.

    python3 scripts/collect_expert.py --games 60 --budget 100 --out data/expert
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from catanatron import Game
from catanatron.models.map import build_map
from catanatron.models.player import Color, RandomPlayer
from catanbot.policy import RecordingAlphaBeta

ap = argparse.ArgumentParser()
ap.add_argument("--games", type=int, default=60)
ap.add_argument("--budget", type=float, default=100.0)
ap.add_argument("--depth", type=int, default=2)
ap.add_argument("--map", default="BASE")
ap.add_argument("--out", default="data/expert")
ap.add_argument("--tag", default="expert")
a = ap.parse_args()

os.makedirs(a.out, exist_ok=True)
colors = list(Color)
sink = []
played = wins = 0
started = time.time()
while played < a.games and time.time() - started < a.budget:
    seat = played % 4
    players = []
    for i, c in enumerate(colors):
        players.append(RecordingAlphaBeta(c, depth=a.depth, sink=sink, map_type=a.map)
                       if i == seat else RandomPlayer(c))
    game = Game(players, vps_to_win=10, catan_map=build_map(a.map, "official_spiral"))
    game.play()
    if game.winning_color() == colors[seat]:
        wins += 1
    played += 1

elapsed = time.time() - started
if sink:
    X = np.stack([r[0] for r in sink])
    y = np.asarray([r[1] for r in sink], dtype=np.int64)
    masks = np.stack([r[2] for r in sink])
    path = os.path.join(a.out, f"{a.tag}_{int(time.time())}.npz")
    np.savez_compressed(path, X=X, y=y, masks=masks)
else:
    path = None
total = 0
for f in glob.glob(os.path.join(a.out, "*.npz")):
    with np.load(f) as d:
        total += len(d["y"])
print(json.dumps({"games": played, "expert_wins": wins, "decisions": len(sink),
                  "seconds": round(elapsed, 1), "chunk": path,
                  "total_decisions_on_disk": total, "games_per_sec": round(played / elapsed, 3)}))
