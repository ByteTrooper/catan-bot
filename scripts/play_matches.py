#!/usr/bin/env python3
"""Play N games between named Catanatron bots and print/save the win rates.

    python3 scripts/play_matches.py --players AB,R --games 500
    python3 scripts/play_matches.py --players AB,R,R,R --games 200 --no-rotate
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from catanbot.harness import play_matches

ap = argparse.ArgumentParser()
ap.add_argument("--players", default="AB,R")
ap.add_argument("--games", type=int, default=100)
ap.add_argument("--map", default="BASE", choices=["BASE", "MINI", "TOURNAMENT"])
ap.add_argument("--vps", type=int, default=10)
ap.add_argument("--no-rotate", action="store_true")
ap.add_argument("--max-seconds", type=float, default=None)
ap.add_argument("--out", default=None)
a = ap.parse_args()

res = play_matches(a.players.split(","), a.games, rotate=not a.no_rotate,
                   map_type=a.map, vps_to_win=a.vps, max_seconds=a.max_seconds)
print(json.dumps(res, indent=2))
if a.out:
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")
