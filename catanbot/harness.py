"""Play N games between named Catanatron bots and report win rates.

Seats rotate every game so a win rate is not a first-seat artefact.
"""
import json
import time

from catanatron import Game
from catanatron.models.map import build_map
from catanatron.models.player import Color
from catanatron.players import register_builtins
from catanatron.registry import REGISTRY

register_builtins()

# keys accepted by the registry (see catanatron.players.register_builtins)
PLAYER_KEYS = ("R", "W", "VP", "F", "G", "M", "AB", "SAB")


def play_matches(specs, games, rotate=True, map_type="BASE", vps_to_win=10, seed=None,
                 max_seconds=None):
    """Play `games` games between the given specs. Returns a result dict."""
    specs = [s.strip() for s in specs]
    for s in specs:
        key = s.split(":")[0].upper()
        if key not in PLAYER_KEYS:
            raise ValueError(f"unknown player spec {s!r}; known: {PLAYER_KEYS}")
    if not 2 <= len(specs) <= 4:
        raise ValueError(f"a game needs 2 to 4 seats, got {len(specs)}")

    colors = list(Color)[: len(specs)]
    wins = {s: 0 for s in specs}
    unfinished = 0
    turns = 0
    started = time.time()
    played = 0

    while played < games:
        if max_seconds is not None and time.time() - started > max_seconds:
            break
        order = list(range(len(specs)))
        if rotate:
            k = played % len(specs)
            order = order[k:] + order[:k]
        seated = [REGISTRY.build(specs[j], c) for j, c in zip(order, colors)]
        game = Game(seated, seed=None if seed is None else seed + played,
                    vps_to_win=vps_to_win,
                    catan_map=build_map(map_type, "official_spiral"))
        game.play()
        winner = game.winning_color()
        played += 1
        turns += game.state.num_turns
        if winner is None:
            unfinished += 1
        else:
            seat = [p.color for p in seated].index(winner)
            wins[specs[order[seat]]] += 1

    elapsed = time.time() - started
    decided = played - unfinished
    return {
        "specs": specs,
        "rotate": rotate,
        "map": map_type,
        "vps_to_win": vps_to_win,
        "games": played,
        "unfinished": unfinished,
        "seconds": round(elapsed, 2),
        "games_per_sec": round(played / elapsed, 3) if elapsed else None,
        "sec_per_game": round(elapsed / played, 3) if played else None,
        "avg_turns": round(turns / played, 1) if played else None,
        "wins": wins,
        "win_rate": {s: round(wins[s] / decided, 4) if decided else None for s in specs},
    }


if __name__ == "__main__":
    print(json.dumps(play_matches(["AB", "R"], 1)))
