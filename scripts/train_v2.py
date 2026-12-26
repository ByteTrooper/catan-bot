#!/usr/bin/env python3
"""Train the behaviour-cloning net on collected chunks, with a held-out chunk.

    python3 scripts/train_v2.py --data data/expert --epochs 12 --out models/bc_4p_v1.npz
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from catanbot import bc

ap = argparse.ArgumentParser()
ap.add_argument("--data", action="append", default=None,
                help="directories of chunk files (repeatable); last one is used as holdout")
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--hidden", type=int, default=256)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="models/bc_4p_v1.npz")
ap.add_argument("--meta", default=None)
a = ap.parse_args()
dirs = a.data or ["data/expert"]

def load(files):
    Xs, ys, ms = [], [], []
    for f in files:
        with np.load(f) as d:
            Xs.append(d["X"]); ys.append(d["y"]); ms.append(d["masks"])
    return (np.concatenate(Xs), np.concatenate(ys), np.concatenate(ms))

files = []
for d in dirs:
    files.extend(sorted(glob.glob(os.path.join(d, "*.npz"))))
if not files:
    raise SystemExit(f"no chunks under {dirs}")
holdout_files = files[-1:] if len(files) > 1 else []
train_files = files[:-1] if holdout_files else files
X, y, masks = load(train_files)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
net, info = bc.train(X, y, masks, n_hidden=a.hidden, epochs=a.epochs, lr=a.lr,
                     seed=a.seed, verbose=True)
net.save(a.out)
meta = {"train_files": len(train_files), "holdout_files": len(holdout_files),
        "train_samples": int(len(y)), "n_in": int(X.shape[1]), "n_out": int(masks.shape[1]),
        "hidden": a.hidden, "epochs": a.epochs, "lr": a.lr,
        "train_acc": info["history"][-1]["train_acc"], "train": info,
        "model": a.out, "data_dirs": dirs}
if holdout_files:
    Xh, yh, mh = load(holdout_files)
    meta["holdout_samples"] = int(len(yh))
    meta["holdout_acc"] = round(bc.accuracy(net, Xh, yh, mh, limit=len(yh)), 4)
print(json.dumps({k: v for k, v in meta.items() if k != "train"}, indent=2))
if a.meta:
    with open(a.meta, "w") as f:
        json.dump(meta, f, indent=2)
