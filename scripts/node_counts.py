"""Instrument the search: leaves evaluated per decision, at each depth, on the same positions.

The point is to prove what each depth setting actually does before reading any win
rate off it. Four candidates and a four-candidate reply set should give 4 leaves at
depth 1, 16 at depth 2 and 64 at depth 3 (fewer when a node has fewer than four
playable actions, or when a child is already won).

    PYTHONHASHSEED=0 python3 scripts/node_counts.py
"""
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from catanatron import Game
from catanatron.models.map import build_map
from catanatron.models.player import Color
from catanatron.players import register_builtins
from catanatron.registry import REGISTRY

from catanbot.bc import PolicyNet
from catanbot.policy import SearchPolicyPlayer

register_builtins()
COLORS = [Color.BLUE, Color.RED, Color.WHITE, Color.ORANGE]
NET = PolicyNet.load(os.path.join(ROOT, "models/bc_4p_dagger.npz"))


def snapshots(n=6, seed=4242):
    """Real mid-game positions where it is our seat's turn and there is a choice."""
    seated = [REGISTRY.build("AB", COLORS[0]), REGISTRY.build("R", COLORS[1]),
              REGISTRY.build("R", COLORS[2]), REGISTRY.build("R", COLORS[3])]
    random.seed(seed)
    game = Game(seated, seed=seed, vps_to_win=10,
                catan_map=build_map("BASE", "official_spiral"))
    out = []
    while game.winning_color() is None and len(out) < n:
        color = game.state.current_color()
        actions = game.playable_actions
        if color == COLORS[0] and len(actions) > 1:
            out.append(game.copy())
        game.play_tick()
    return out


def main():
    snaps = snapshots()
    print(f"{len(snaps)} positions captured; candidates and leaves per decision\n")
    print(f"{'turn':>5} {'actions':>8} " + " ".join(f"{'d'+str(d)+' cand':>9} {'leaves':>7}" for d in (1, 2, 3)))
    totals = {d: [] for d in (1, 2, 3)}
    for snap in snaps:
        row = [f"{snap.state.num_turns:>5}", f"{len(snap.playable_actions):>8}"]
        for depth in (1, 2, 3):
            g = snap.copy()
            player = SearchPolicyPlayer(COLORS[0], NET, top_k=4, depth=depth)
            cand = len(player._candidates(g, COLORS[0],
                                          {i: a for i, a in enumerate(g.playable_actions)}))
            player.decide(g, list(g.playable_actions))
            totals[depth].append((cand, player.leaves))
            row.append(f"{cand:>9} {player.leaves:>7}")
        print(" ".join(row))
    print()
    for depth in (1, 2, 3):
        cands = sum(c for c, _ in totals[depth]) / len(totals[depth])
        leaves = sum(l for _, l in totals[depth]) / len(totals[depth])
        print(f"depth {depth}: mean candidates {cands:.2f}, mean leaves per decision {leaves:.2f}")


if __name__ == "__main__":
    main()
