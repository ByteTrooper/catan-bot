#!/usr/bin/env python3
"""DAgger round: let the policy play, have AlphaBeta label the states it reaches.

    python3 scripts/dagger.py --model models/bc_4p_v1.npz --games 60 --budget 100 --out data/dagger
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
from catanbot.bc import PolicyNet
from catanbot.policy import DaggerPolicyPlayer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--games", type=int, default=60)
ap.add_argument("--budget", type=float, default=100.0)
ap.add_argument("--depth", type=int, default=2)
ap.add_argument("--map", default="BASE")
ap.add_argument("--out", default="data/dagger")
ap.add_argument("--tag", default="dagger")
a = ap.parse_args()

os.makedirs(a.out, exist_ok=True)
net = PolicyNet.load(a.model)
colors = list(Color)
sink = []
played = 0
started = time.time()
while played < a.games and time.time() - started < a.budget:
    seat = played % 4
    players = []
    for i, c in enumerate(colors):
        players.append(DaggerPolicyPlayer(c, net, teacher_depth=a.depth, sink=sink, map_type=a.map)
                       if i == seat else RandomPlayer(c))
    game = Game(players, vps_to_win=10, catan_map=build_map(a.map, "official_spiral"))
    game.play()
    played += 1
elapsed = time.time() - started
path = None
if sink:
    X = np.stack([r[0] for r in sink]); y = np.asarray([r[1] for r in sink], dtype=np.int64)
    masks = np.stack([r[2] for r in sink])
    path = os.path.join(a.out, f"{a.tag}_{int(time.time())}.npz")
    np.savez_compressed(path, X=X, y=y, masks=masks)
total = sum(len(np.load(f)["y"]) for f in glob.glob(os.path.join(a.out, "*.npz")))
print(json.dumps({"games": played, "labelled_states": len(sink), "seconds": round(elapsed, 1),
                  "chunk": path, "total_on_disk": total}))
