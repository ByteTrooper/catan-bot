#!/usr/bin/env python3
"""Evaluate a saved behaviour-cloning policy against a bot.

    python3 scripts/eval_policy.py --model models/bc_v1.npz --opponent R --games 300
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import catanatron.gym  # noqa: F401
import gymnasium  # noqa: F401
from catanbot.bc import PolicyNet, evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--opponent", default="R", choices=["R", "AB"])
ap.add_argument("--games", type=int, default=200)
ap.add_argument("--vps", type=int, default=10)
ap.add_argument("--max-seconds", type=float, default=None)
ap.add_argument("--out", default=None)
a = ap.parse_args()

net = PolicyNet.load(a.model)
res = evaluate(net, a.games, opponent=a.opponent, vps_to_win=a.vps,
               max_seconds=a.max_seconds)
res["model"] = a.model
print(json.dumps(res, indent=2))
if a.out:
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")
