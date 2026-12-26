"""Wrap a learned policy as a Catanatron Player, and record expert decisions.

The gym env only ever seats the learner first and only plays 1v1. To evaluate
in a real 4-player game, the policy has to be a plain Player: same features,
same action-space integers, any seat.
"""
import numpy as np

from catanatron.features import create_sample, get_feature_ordering
from catanatron.gym.envs.action_space import to_action_space
from catanatron.models.player import Player
from catanatron.players.minimax import AlphaBetaPlayer

DTYPE = np.float32
_NAMES = {}


def action_space_size(player_colors, map_type="BASE"):
    from catanatron.gym.envs.action_space import get_action_array
    return len(get_action_array(tuple(player_colors), map_type))


def feature_names(n_players, map_type="BASE"):
    key = (n_players, map_type)
    if key not in _NAMES:
        _NAMES[key] = get_feature_ordering(n_players, map_type)
    return _NAMES[key]


def observation(game, color, n_players=None, map_type="BASE"):
    """Same vector the gym env hands the learner, for any seat."""
    n = n_players or len(game.state.colors)
    sample = create_sample(game, color)
    return np.array([sample[f] for f in feature_names(n, map_type)], dtype=DTYPE)


def action_int(action, player_colors, map_type="BASE"):
    return to_action_space(action, tuple(player_colors), map_type)


def valid_action_map(game, player_colors, map_type="BASE"):
    """{action_int: catan Action} for the actions currently playable."""
    out = {}
    for a in game.playable_actions:
        try:
            out[action_int(a, player_colors, map_type)] = a
        except ValueError:
            continue
    return out


def action_mask(game, player_colors, map_type="BASE", size=None):
    m = valid_action_map(game, player_colors, map_type)
    size = size or (max(m) + 1 if m else 0)
    mask = np.zeros(size, dtype=bool)
    for i in m:
        if i < size:
            mask[i] = True
    return mask


class PolicyPlayer(Player):
    """Plays the net's highest-logit valid action."""

    def __init__(self, color, net, map_type="BASE"):
        super().__init__(color)
        self.net = net
        self.map_type = map_type
        self.fallbacks = 0
        self.decisions = 0

    def decide(self, game, playable_actions):
        if len(playable_actions) == 1:
            return playable_actions[0]
        colors = tuple(game.state.colors)
        mapping = valid_action_map(game, colors, self.map_type)
        if not mapping:
            self.fallbacks += 1
            return game.state.random.choice(playable_actions)
        obs = observation(game, self.color, len(colors), self.map_type)
        logits = self.net.logits(obs[None, :])[0]
        best_int = max(mapping, key=lambda i: logits[i])
        self.decisions += 1
        return mapping[best_int]


class RecordingAlphaBeta(AlphaBetaPlayer):
    """AlphaBeta that also stores (observation, action int) for every decision."""

    def __init__(self, color, depth=2, sink=None, map_type="BASE"):
        super().__init__(color, AlphaBetaPlayer.Params(depth=depth))
        self.sink = sink
        self.map_type = map_type

    def decide(self, game, playable_actions):
        chosen = super().decide(game, playable_actions)
        if self.sink is None or len(playable_actions) == 1:
            return chosen
        colors = tuple(game.state.colors)
        try:
            target = action_int(chosen, colors, self.map_type)
        except ValueError:
            return chosen
        mask = action_mask(game, colors, self.map_type, size=action_space_size(colors, self.map_type))
        obs = observation(game, self.color, len(colors), self.map_type)
        self.sink.append((obs, target, mask))
        return chosen


class DaggerPolicyPlayer(PolicyPlayer):
    """Plays the net, but asks AlphaBeta what it would do at each of its states."""

    def __init__(self, color, net, teacher_depth=2, sink=None, map_type="BASE"):
        super().__init__(color, net, map_type)
        self.teacher = AlphaBetaPlayer(color, AlphaBetaPlayer.Params(depth=teacher_depth))
        self.sink = sink

    def decide(self, game, playable_actions):
        if self.sink is not None and len(playable_actions) > 1:
            colors = tuple(game.state.colors)
            try:
                teacher_choice = self.teacher.decide(game.copy(), list(playable_actions))
                target = action_int(teacher_choice, colors, self.map_type)
                mask = action_mask(game, colors, self.map_type,
                                   size=action_space_size(colors, self.map_type))
                obs = observation(game, self.color, len(colors), self.map_type)
                self.sink.append((obs, target, mask))
            except ValueError:
                pass
        return super().decide(game, playable_actions)


class SearchPolicyPlayer(PolicyPlayer):
    """The clone proposes its top-k moves; a 1-ply value check picks among them.

    No training: the clone supplies the candidate set, Catanatron's value function
    supplies the judgement of the resulting position.
    """

    def __init__(self, color, net, top_k=4, value_name="base_fn", map_type="BASE"):
        super().__init__(color, net, map_type)
        from catanatron.players.value import get_value_fn
        self.top_k = top_k
        self.value_fn = get_value_fn(value_name, None)
        self.searched = 0

    def decide(self, game, playable_actions):
        if len(playable_actions) == 1:
            return playable_actions[0]
        colors = tuple(game.state.colors)
        mapping = valid_action_map(game, colors, self.map_type)
        if not mapping:
            self.fallbacks += 1
            return game.state.random.choice(playable_actions)
        obs = observation(game, self.color, len(colors), self.map_type)
        logits = self.net.logits(obs[None, :])[0]
        candidates = sorted(mapping, key=lambda i: -logits[i])[: self.top_k]
        best, best_value = None, float("-inf")
        for i in candidates:
            probe = game.copy()
            try:
                probe.execute(mapping[i])
                value = self.value_fn(probe, self.color)
            except Exception:
                continue
            if value > best_value:
                best_value, best = value, mapping[i]
        self.searched += 1
        return best if best is not None else mapping[candidates[0]]
