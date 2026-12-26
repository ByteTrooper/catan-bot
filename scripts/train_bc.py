#!/usr/bin/env python3
"""Collect AlphaBeta decisions and train the behaviour-cloning policy.

    python3 scripts/train_bc.py --games 60 --epochs 12 --out models/bc_v1.npz
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import catanatron.gym  # noqa: F401
import gymnasium  # noqa: F401
from catanbot import bc

ap = argparse.ArgumentParser()
ap.add_argument("--games", type=int, default=60)
ap.add_argument("--opponent", default="R", choices=["R", "AB"])
ap.add_argument("--expert-depth", type=int, default=2)
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--hidden", type=int, default=256)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--out", default="models/bc_v1.npz")
ap.add_argument("--max-collect-seconds", type=float, default=None)
ap.add_argument("--meta", default=None)
ap.add_argument("--save-data", default=None)
a = ap.parse_args()

t0 = time.time()
for d in ("models", "results"):
    os.makedirs(d, exist_ok=True)
X, y, masks, collect_info = bc.collect(a.games, opponent=a.opponent,
                                       expert_depth=a.expert_depth,
                                       max_seconds=a.max_collect_seconds)
print(json.dumps({"collected": collect_info}), flush=True)
if a.save_data:
    import numpy as np
    np.savez_compressed(a.save_data, X=X, y=y, masks=masks)
net, train_info = bc.train(X, y, masks, n_hidden=a.hidden, epochs=a.epochs,
                           lr=a.lr, verbose=True)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
net.save(a.out)
meta = {"games": collect_info["games"], "decisions": collect_info["decisions"],
        "collect_seconds": collect_info["seconds"], "expert": f"AlphaBeta depth {a.expert_depth}",
        "opponent_during_collection": a.opponent, "hidden": a.hidden,
        "epochs": a.epochs, "lr": a.lr, "train": train_info,
        "total_seconds": round(time.time() - t0, 1), "model": a.out}
if a.meta:
    with open(a.meta, "w") as f:
        json.dump(meta, f, indent=2)
print(json.dumps({k: v for k, v in meta.items() if k != "train"}))
