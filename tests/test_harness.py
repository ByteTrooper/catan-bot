#!/usr/bin/env python3
"""Plain-assert tests (no pytest needed): python3 tests/test_harness.py"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import catanatron.gym  # noqa: F401,E402
import gymnasium  # noqa: F401,E402
from catanbot import bc  # noqa: E402
from catanbot.harness import play_matches  # noqa: E402


def test_bad_spec_is_rejected():
    try:
        play_matches(["NOPE", "R"], 1)
    except ValueError as e:
        assert "unknown player spec" in str(e)
    else:
        raise AssertionError("unknown spec was accepted")


def test_one_seat_is_rejected():
    try:
        play_matches(["R"], 1)
    except ValueError:
        pass
    else:
        raise AssertionError("a one-seat game was accepted")


def test_match_totals():
    res = play_matches(["W", "R", "R", "R"], 8, rotate=True)
    assert res["games"] == 8, res
    assert sum(res["wins"].values()) + res["unfinished"] == 8, res
    assert res["avg_turns"] > 0


def test_masked_softmax_and_action_choice():
    net = bc.PolicyNet(4, 3, 5, seed=0)
    X = np.zeros((2, 4), dtype=np.float32)
    masks = np.array([[True, False, True, False, True], [False, True, True, True, False]])
    logp = bc._masked_log_softmax(net.logits(X), masks)
    assert np.allclose(np.exp(logp).sum(axis=1), 1.0), logp
    assert np.all(logp[~masks] < -100), "invalid actions were not suppressed"
    obs = np.zeros(4, dtype=np.float32)
    a = net.act(obs, [1, 3])
    assert a in (1, 3), a


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("all tests passed")
