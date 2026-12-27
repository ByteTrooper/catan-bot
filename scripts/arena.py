"""Two-arm arena, interleaved game by game in one process.

Why interleaved: Catanatron is not bit-reproducible across processes (sets of
Actions iterate in a process-dependent order), and two blocked runs of the same
bot landed 12.4 points apart. Playing game i for arm A and then for arm B in the
same process puts any process-level drift on both arms.

Each run appends one JSON object per game to its own JSONL, so a restart costs
only the games in flight. --chunk-seconds stops cleanly before the caller's wall
limit; rerun the same command to continue where it stopped.

    PYTHONHASHSEED=0 python3 scripts/arena.py \
        --arm-a bot:models/bc_4p_dagger.npz:4:3 \
        --arm-b bot:models/bc_4p_dagger.npz:4:2 \
        --table AB,R,R --games 400 \
        --out-a results/arena/q1_d3.jsonl --out-b results/arena/q1_d2.jsonl \
        --chunk-seconds 95 --seed-base 20261228
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from catanatron import Game
from catanatron.models.map import build_map
from catanatron.models.player import Color
from catanatron.players import register_builtins
from catanatron.registry import REGISTRY

from catanbot.bc import PolicyNet
from catanbot.policy import PolicyPlayer, SearchPolicyPlayer

register_builtins()
COLORS = [Color.BLUE, Color.RED, Color.WHITE, Color.ORANGE]
_NETS = {}


def build(spec, color):
    """Builtin keys go through the registry; `bot:<net>:<top_k>[:<depth>]` builds ours."""
    if spec.split(":")[0] == "clone":
        parts = spec.split(":")
        path = parts[1] if os.path.isabs(parts[1]) else os.path.join(ROOT, parts[1])
        if path not in _NETS:
            _NETS[path] = PolicyNet.load(path)
        return PolicyPlayer(color, _NETS[path])
    if spec.split(":")[0] == "bot":
        parts = spec.split(":")
        path = parts[1] if os.path.isabs(parts[1]) else os.path.join(ROOT, parts[1])
        top_k = int(parts[2]) if len(parts) > 2 else 4
        depth = int(parts[3]) if len(parts) > 3 else 1
        freeze = bool(int(parts[4])) if len(parts) > 4 else True
        if path not in _NETS:
            _NETS[path] = PolicyNet.load(path)
        return SearchPolicyPlayer(color, _NETS[path], top_k=top_k, depth=depth,
                                  freeze_rng=freeze)
    return REGISTRY.build(spec, color)


def play(specs, seed):
    """One game. specs[0] is the arm's seat; seats rotate with the game index."""
    seated = [build(s, c) for s, c in zip(specs, COLORS)]
    game = Game(seated, seed=seed, vps_to_win=10,
                catan_map=build_map("BASE", "official_spiral"))
    game.play()
    winner = game.winning_color()
    return game, winner, seated


def done_games(path):
    seen = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a torn last line after a kill
                seen[r["game"]] = r
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-a", required=True)
    ap.add_argument("--arm-b", required=True)
    ap.add_argument("--arm-c", default=None)
    ap.add_argument("--out-c", default=None)
    ap.add_argument("--table", default="AB,R,R",
                    help="the other seats, in order (comma separated)")
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--out-a", required=True)
    ap.add_argument("--out-b", required=True)
    ap.add_argument("--chunk-seconds", type=float, default=95)
    ap.add_argument("--seed-base", type=int, default=20261228)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    others = [s.strip() for s in args.table.split(",") if s.strip()]
    arms = {"a": (args.arm_a, args.out_a), "b": (args.arm_b, args.out_b)}
    if args.arm_c:
        if not args.out_c:
            raise SystemExit("--arm-c needs --out-c")
        arms["c"] = (args.arm_c, args.out_c)
    seen = {k: done_games(v[1]) for k, v in arms.items()}
    os.makedirs(os.path.dirname(os.path.abspath(args.out_a)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_b)), exist_ok=True)
    for _, path in arms.values():
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    started = time.time()
    played = {k: 0 for k in arms}
    for i in range(args.games):
        if time.time() - started > args.chunk_seconds:
            break
        todo = [k for k in arms if i not in seen[k]]
        if not todo:
            continue
        # Same seat rotation and same seed for both arms on game i.
        rotation = i % (len(others) + 1)
        base = [None] + others  # slot 0 is the arm
        order = base[rotation:] + base[:rotation]
        for k in todo:
            spec, path = arms[k]
            specs = [spec if s is None else s for s in order]
            seat = specs.index(spec)
            seed = args.seed_base + i
            random.seed(seed)
            np.random.seed(seed % (2 ** 32))
            t0 = time.time()
            game, winner, seated = play(specs, seed)
            secs = round(time.time() - t0, 3)
            winner_spec = None
            if winner is not None:
                winner_spec = specs[list(COLORS[:len(specs)]).index(winner)]
            rec = {
                "game": i, "arm": k, "spec": spec, "table": ",".join(specs),
                "seed": seed, "seat": seat,
                "winner": winner_spec,
                "won": 1 if winner_spec == spec else 0,
                "unfinished": 1 if winner is None else 0,
                "turns": game.state.num_turns, "secs": secs,
                "leaves": sum(getattr(p, "leaves", 0) for p in seated),
                "searched": sum(getattr(p, "searched", 0) for p in seated),
                "tag": args.tag, "ts": int(time.time()),
            }
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            seen[k][i] = rec
            played[k] += 1
    elapsed = time.time() - started
    total = {k: len(v) for k, v in seen.items()}
    print(json.dumps({"played_this_chunk": played, "total": total,
                      "target": args.games, "seconds": round(elapsed, 1)}))


if __name__ == "__main__":
    main()
