#!/usr/bin/env python3
"""Plain-assert tests for scripts/analyze.py: python3 tests/test_analyze.py

Covers the two cases that used to pass quietly: two files with no games in
common, and a paired set too small to carry an interval.
"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "analyze.py")


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def game(index, won, seed=1000):
    return {"game": index, "arm": "a", "spec": "bot:m.npz:4:1", "table": "t",
            "seed": seed + index, "seat": 0, "winner": "x", "won": won,
            "unfinished": 0, "turns": 60, "secs": 1.0, "leaves": 100,
            "searched": 40, "tag": "t", "ts": 1}


def run(a, b):
    return subprocess.run([sys.executable, SCRIPT, a, b],
                          capture_output=True, text=True)


def test_no_common_games_says_so_and_exits_nonzero():
    with tempfile.TemporaryDirectory() as d:
        a = os.path.join(d, "a.jsonl")
        b = os.path.join(d, "b.jsonl")
        write_jsonl(a, [game(0, 1)])
        write_jsonl(b, [game(5, 1)])
        r = run(a, b)
        assert r.returncode == 2, r
        assert "nothing to compare" in r.stdout, r.stdout


def test_one_paired_game_has_no_nan_interval():
    with tempfile.TemporaryDirectory() as d:
        a = os.path.join(d, "a.jsonl")
        write_jsonl(a, [game(0, 1)])
        r = run(a, a)
        assert r.returncode == 0, r
        assert "nan" not in r.stdout.lower(), r.stdout
        assert "at least two paired games" in r.stdout, r.stdout


def test_published_pair_still_reports_the_paired_interval():
    a = os.path.join(ROOT, "results", "arena", "q1_d2.jsonl")
    b = os.path.join(ROOT, "results", "arena", "q1_d1.jsonl")
    r = run(a, b)
    assert r.returncode == 0, r
    assert "+6.2 points" in r.stdout, r.stdout
    assert "normal 95%" in r.stdout and "bootstrap 95%" in r.stdout, r.stdout


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("all tests passed")
