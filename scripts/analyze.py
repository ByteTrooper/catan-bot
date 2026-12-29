"""Paired analysis of two arena JSONLs: win rates, paired difference, McNemar.

    python3 scripts/analyze.py results/arena/q1_d3.jsonl results/arena/q1_d2.jsonl

Reports each arm's win rate with a Wilson 95% interval, the paired difference
(mean of per-game differences, which is what interleaving buys) with a normal
and a bootstrap interval, and an exact McNemar test on the discordant games.
"""
import json
import math
import random
import sys


def load(path):
    out = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            out[r["game"]] = r
    return out


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, centre - half, centre + half)


def mean_ci(xs, z=1.959963984540054):
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, float("nan"), float("nan")
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    se = math.sqrt(var / n)
    return m, m - z * se, m + z * se


def boot_ci(xs, iters=20000, seed=7):
    rng = random.Random(seed)
    n = len(xs)
    means = []
    for _ in range(iters):
        means.append(sum(xs[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return means[int(0.025 * iters)], means[int(0.975 * iters)]


def binom_two_sided(k, n):
    """Exact two-sided binomial p for k successes out of n at p=0.5."""
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main():
    a_path, b_path = sys.argv[1], sys.argv[2]
    A, B = load(a_path), load(b_path)
    games = sorted(set(A) & set(B))
    n = len(games)
    print(f"arm A: {a_path}\narm B: {b_path}")
    print(f"games in common: {n} (A has {len(A)}, B has {len(B)})")
    if n == 0:
        print("no games in common, so there is nothing to compare")
        sys.exit(2)
    for name, D in (("A", A), ("B", B)):
        recs = [D[g] for g in games]
        k = sum(r["won"] for r in recs)
        p, lo, hi = wilson(k, n)
        turns = sum(r["turns"] for r in recs) / n
        secs = sum(r["secs"] for r in recs) / n
        unf = sum(r["unfinished"] for r in recs)
        print(f"{name}: {k}/{n} = {100*p:.1f}%  Wilson 95% [{100*lo:.1f}, {100*hi:.1f}]"
              f"  turns {turns:.1f}  {secs:.2f}s/game  unfinished {unf}")
    diffs = [A[g]["won"] - B[g]["won"] for g in games]
    m, lo, hi = mean_ci(diffs)
    blo, bhi = boot_ci(diffs)
    b = sum(1 for g in games if A[g]["won"] == 1 and B[g]["won"] == 0)
    c = sum(1 for g in games if A[g]["won"] == 0 and B[g]["won"] == 1)
    p_mc = binom_two_sided(min(b, c), b + c)
    if n < 2:
        spread = "no interval: a paired interval needs at least two paired games"
    else:
        spread = (f"normal 95% [{100*lo:+.1f}, {100*hi:+.1f}]"
                  f"  bootstrap 95% [{100*blo:+.1f}, {100*bhi:+.1f}]")
    print(f"\npaired diff (A-B): {100*m:+.1f} points  {spread}")
    print(f"discordant: A wins {b}, B wins {c}  McNemar exact p = {p_mc:.4g}")
    both = sum(1 for g in games if A[g]["won"] == 1 and B[g]["won"] == 1)
    neither = sum(1 for g in games if A[g]["won"] == 0 and B[g]["won"] == 0)
    print(f"both won {both}, neither won {neither}")


if __name__ == "__main__":
    main()
