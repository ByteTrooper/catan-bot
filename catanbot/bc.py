"""Behaviour cloning: learn a policy from AlphaBeta's own decisions.

Data comes from the Catanatron gym env (1v1, p0 = our seat). The expert plays
our seat, the opponent is a bot, and every expert decision is stored as
(observation vector, chosen action int). The learner is a small numpy MLP
trained with masked softmax cross-entropy.
"""
import json
import time

import numpy as np

import catanatron.gym  # noqa: F401  (registers the gym env)
import gymnasium as gym
from catanatron.gym.envs.action_space import from_action_space
from catanatron.models.player import Color, RandomPlayer
from catanatron.players.minimax import AlphaBetaPlayer

ENV_ID = "catanatron/Catanatron-v0"


def make_env(opponent="R", vps_to_win=10):
    enemies = {"R": RandomPlayer, "AB": AlphaBetaPlayer}[opponent]
    return gym.make(ENV_ID, config={"enemies": [enemies(Color.RED)],
                                    "vps_to_win": vps_to_win})


def _as_int_actions(env, valid_ints):
    u = env.unwrapped
    return [from_action_space(i, u.p0.color, u.player_colors, u.map_type) for i in valid_ints]


def collect(games, opponent="R", expert_depth=2, max_seconds=None, verbose=False):
    """Play `games` games with AlphaBeta in our seat; return arrays X, y, masks."""
    env = make_env(opponent)
    expert = AlphaBetaPlayer(Color.BLUE, AlphaBetaPlayer.Params(depth=expert_depth))
    X, y, masks = [], [], []
    started = time.time()
    played = 0
    decisions = 0
    while played < games:
        if max_seconds is not None and time.time() - started > max_seconds:
            break
        obs, info = env.reset()
        played += 1
        while True:
            valid = info["valid_actions"]
            catan_actions = _as_int_actions(env, valid)
            chosen = expert.decide(env.unwrapped.game, catan_actions)
            try:
                target = valid[catan_actions.index(chosen)]
            except ValueError:  # expert picked outside the env's action space
                target = valid[0]
            mask = np.zeros(env.action_space.n, dtype=bool)
            mask[valid] = True
            X.append(np.asarray(obs, dtype=np.float32))
            y.append(target)
            masks.append(mask)
            decisions += 1
            obs, _r, terminated, truncated, info = env.step(target)
            if terminated or truncated:
                break
        if verbose and played % 10 == 0:
            print(json.dumps({"games": played, "decisions": decisions,
                              "seconds": round(time.time() - started, 1)}), flush=True)
    env.close()
    return (np.stack(X), np.asarray(y, dtype=np.int64), np.stack(masks),
            {"games": played, "decisions": decisions,
             "seconds": round(time.time() - started, 2)})


class PolicyNet:
    """One hidden layer MLP, numpy only. Saves/loads to .npz."""

    def __init__(self, n_in, n_hidden, n_out, seed=0):
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.normal(0, np.sqrt(2.0 / n_in), (n_in, n_hidden)).astype(np.float32),
            "b1": np.zeros(n_hidden, dtype=np.float32),
            "W2": rng.normal(0, np.sqrt(1.0 / n_hidden), (n_hidden, n_out)).astype(np.float32),
            "b2": np.zeros(n_out, dtype=np.float32),
        }

    def logits(self, X):
        p = self.params
        h = np.maximum(X @ p["W1"] + p["b1"], 0.0)
        return h @ p["W2"] + p["b2"]

    def act(self, obs, valid_ints):
        logits = self.logits(np.asarray(obs, dtype=np.float32)[None, :])[0]
        best = None
        for i in valid_ints:
            if best is None or logits[i] > logits[best]:
                best = i
        return int(best)

    def save(self, path):
        np.savez(path, **self.params)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        net = cls(d["W1"].shape[0], d["W1"].shape[1], d["W2"].shape[1])
        net.params = {k: d[k] for k in ("W1", "b1", "W2", "b2")}
        return net


def _masked_log_softmax(logits, masks):
    logits = np.where(masks, logits, -1e9)
    logits = logits - logits.max(axis=1, keepdims=True)
    logsumexp = np.log(np.exp(logits).sum(axis=1, keepdims=True))
    return logits - logsumexp


def train(X, y, masks, n_hidden=256, epochs=20, batch=256, lr=1e-3, seed=0,
          verbose=False):
    n, n_in = X.shape
    n_out = masks.shape[1]
    net = PolicyNet(n_in, n_hidden, n_out, seed=seed)
    rng = np.random.default_rng(seed)
    m = {k: np.zeros_like(v) for k, v in net.params.items()}
    v = {k: np.zeros_like(v) for k, v in net.params.items()}
    b1, b2, step = 0.9, 0.999, 0
    history = []
    started = time.time()
    for epoch in range(epochs):
        order = rng.permutation(n)
        total = 0.0
        for start in range(0, n, batch):
            idx = order[start:start + batch]
            xb, yb, mb = X[idx], y[idx], masks[idx]
            p = net.params
            h_pre = xb @ p["W1"] + p["b1"]
            h = np.maximum(h_pre, 0.0)
            logits = h @ p["W2"] + p["b2"]
            logp = _masked_log_softmax(logits, mb)
            loss = -logp[np.arange(len(yb)), yb].mean()
            total += loss * len(yb)
            # gradients
            g = np.exp(logp)
            g[np.arange(len(yb)), yb] -= 1.0
            g /= len(yb)
            gW2 = h.T @ g
            gb2 = g.sum(axis=0)
            gh = g @ p["W2"].T
            gh[h_pre <= 0] = 0.0
            gW1 = xb.T @ gh
            gb1 = gh.sum(axis=0)
            grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2}
            step += 1
            for k, gk in grads.items():
                m[k] = b1 * m[k] + (1 - b1) * gk
                v[k] = b2 * v[k] + (1 - b2) * gk * gk
                mhat = m[k] / (1 - b1 ** step)
                vhat = v[k] / (1 - b2 ** step)
                p[k] -= (lr * mhat / (np.sqrt(vhat) + 1e-8)).astype(np.float32)
        acc = accuracy(net, X, y, masks)
        history.append({"epoch": epoch + 1, "loss": round(float(total) / n, 4),
                        "train_acc": round(acc, 4)})
        if verbose:
            print(json.dumps(history[-1]), flush=True)
    return net, {"history": history, "train_seconds": round(time.time() - started, 2),
                 "samples": int(n)}


def accuracy(net, X, y, masks, limit=20000):
    X, y, masks = X[:limit], y[:limit], masks[:limit]
    logits = np.where(masks, net.logits(X), -1e9)
    return float((logits.argmax(axis=1) == y).mean())


def evaluate(net, games, opponent="R", vps_to_win=10, max_seconds=None):
    """Play the learned policy (our seat) against `opponent`; return win rate."""
    env = make_env(opponent, vps_to_win)
    started = time.time()
    played = wins = steps = 0
    while played < games:
        if max_seconds is not None and time.time() - started > max_seconds:
            break
        obs, info = env.reset()
        played += 1
        while True:
            action = net.act(obs, info["valid_actions"])
            obs, _r, terminated, truncated, info = env.step(action)
            steps += 1
            if terminated or truncated:
                break
        winner = env.unwrapped.game.winning_color()
        if winner is not None and winner == env.unwrapped.p0.color:
            wins += 1
    env.close()
    elapsed = time.time() - started
    return {"opponent": opponent, "games": played, "wins": wins,
            "win_rate": round(wins / played, 4) if played else None,
            "seconds": round(elapsed, 2),
            "games_per_sec": round(played / elapsed, 3) if elapsed else None,
            "steps_per_sec": round(steps / elapsed, 1) if elapsed else None}
