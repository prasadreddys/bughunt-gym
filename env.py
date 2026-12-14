"""Bug-hunting environment. Pure Python stdlib, no external deps.

Interface (Gym-style, wrapper-ready):
    env = BugHuntEnv(difficulty=2)
    obs = env.reset(seed=42)
    obs, reward, done, info = env.step(action)

Actions are tuples:
    ("probe", fn_index)              cost: 1 budget, small reward cost.
                                     Reveals a noisy per-class suspicion
                                     signal computed from TRUE features.
    ("flag", fn_index, class_name)   cost: 1 budget. Scored immediately:
                                     +severity if (fn, class) is a planted
                                     bug, -FP_PENALTY otherwise. Each
                                     function can be flagged once.
    ("submit",)                      ends the episode.

Episode also ends when the action budget is exhausted. Unflagged bugs
earn nothing (missed recall is the opportunity cost); there is no
extra miss penalty, so flagging is only worth it when suspicion is
real — the precision/recall trade-off is the game.

Observation is a dict:
    features:      N x len(FEATURES) matrix. At difficulty 2/3 this is a
                   noisy view of the true features (binary features
                   flipped with tier probability), fixed for the episode.
    budget_left:   actions remaining.
    probe_signals: {fn_index: {class_name: score 0..1}} for probed fns.
    flags:         list of (fn_index, class_name) placed so far.
    difficulty:    tier.

Integer action encoding for RL wrappers: see encode_action/decode_action.
"""

import random

from bug_catalogue import BUG_CLASSES, CLASS_NAMES, FEATURES
from generator import N_FUNCTIONS, TIERS, generate

FP_PENALTY = 4.0
PROBE_COST = 0.25
INVALID_PENALTY = 1.0

_BINARY_FEATURES = [f for f in FEATURES
                    if f not in ("external_calls", "state_writes_total")]


class BugHuntEnv:
    def __init__(self, difficulty=1):
        if difficulty not in TIERS:
            raise ValueError("difficulty must be 1, 2 or 3")
        self.difficulty = difficulty
        self.contract = None
        self._rng = None
        self._obs_features = None
        self._budget_left = 0
        self._probe_signals = {}
        self._flags = []
        self._done = True
        self._tp = 0
        self._fp = 0
        self._probes = 0

    # -- core API -----------------------------------------------------
    def reset(self, seed=None):
        if seed is None:
            seed = random.randrange(1 << 30)
        self.contract = generate(seed, self.difficulty)
        self._rng = random.Random(seed * 7919 + self.difficulty)
        tier = TIERS[self.difficulty]
        self._budget_left = tier["budget"]
        self._probe_signals = {}
        self._flags = []
        self._done = False
        self._tp = 0
        self._fp = 0
        self._probes = 0
        self._obs_features = self._noisy_view(tier["feature_noise"])
        return self._observation()

    def step(self, action):
        if self._done:
            raise RuntimeError("episode finished; call reset()")
        kind = action[0]
        reward = 0.0
        info = {"action": action}

        if kind == "submit":
            self._done = True
        elif kind == "probe":
            fn = action[1]
            self._validate_fn(fn)
            self._spend_budget()
            self._probes += 1
            reward -= PROBE_COST
            signal = self._probe_signal(fn)
            self._probe_signals[fn] = signal
            info["probe_signal"] = signal
        elif kind == "flag":
            fn, class_name = action[1], action[2]
            self._validate_fn(fn)
            if class_name not in BUG_CLASSES:
                raise ValueError("unknown bug class: %r" % (class_name,))
            self._spend_budget()
            if any(f == fn for f, _ in self._flags):
                reward -= INVALID_PENALTY
                info["invalid"] = "function already flagged"
            else:
                self._flags.append((fn, class_name))
                if (fn, class_name) in self.contract.bugs:
                    reward += BUG_CLASSES[class_name].severity
                    self._tp += 1
                    info["result"] = "true_positive"
                else:
                    reward -= FP_PENALTY
                    self._fp += 1
                    info["result"] = "false_positive"
        else:
            raise ValueError("unknown action: %r" % (action,))

        if self._budget_left <= 0:
            self._done = True

        if self._done:
            info["episode"] = self._episode_summary()
        return self._observation(), reward, self._done, info

    # -- helpers ------------------------------------------------------
    def _validate_fn(self, fn):
        if not isinstance(fn, int) or not 0 <= fn < N_FUNCTIONS:
            raise ValueError("fn_index out of range: %r" % (fn,))

    def _spend_budget(self):
        self._budget_left -= 1

    def _noisy_view(self, noise):
        matrix = []
        for fn in self.contract.functions:
            row = []
            for feat in FEATURES:
                value = fn[feat]
                if noise and feat in _BINARY_FEATURES \
                        and self._rng.random() < noise:
                    value = 1 - value
                row.append(value)
            matrix.append(row)
        return matrix

    def _probe_signal(self, fn):
        sigma = TIERS[self.difficulty]["probe_noise"]
        true_fn = self.contract.functions[fn]
        signal = {}
        for class_name, bug in BUG_CLASSES.items():
            base = bug.signature_match(true_fn)
            if (fn, class_name) in self.contract.bugs:
                base = max(base, 0.9)
            noisy = base + self._rng.gauss(0, sigma)
            signal[class_name] = round(min(1.0, max(0.0, noisy)), 4)
        return signal

    def _observation(self):
        return {
            "features": [row[:] for row in self._obs_features],
            "budget_left": self._budget_left,
            "probe_signals": {k: dict(v) for k, v in self._probe_signals.items()},
            "flags": list(self._flags),
            "difficulty": self.difficulty,
        }

    def _episode_summary(self):
        total_bugs = len(self.contract.bugs)
        return {
            "true_positives": self._tp,
            "false_positives": self._fp,
            "missed": total_bugs - self._tp,
            "total_bugs": total_bugs,
            "probes_used": self._probes,
            "flags_placed": len(self._flags),
        }


# -- integer action encoding for RL wrappers ---------------------------
# Layout: [0, N) probes, [N, N + N*C) flags, last index submit.
N_ACTIONS = N_FUNCTIONS + N_FUNCTIONS * len(CLASS_NAMES) + 1


def decode_action(code):
    if not 0 <= code < N_ACTIONS:
        raise ValueError("action code out of range: %r" % (code,))
    if code < N_FUNCTIONS:
        return ("probe", code)
    if code == N_ACTIONS - 1:
        return ("submit",)
    rest = code - N_FUNCTIONS
    return ("flag", rest // len(CLASS_NAMES), CLASS_NAMES[rest % len(CLASS_NAMES)])


def encode_action(action):
    if action[0] == "probe":
        return action[1]
    if action[0] == "submit":
        return N_ACTIONS - 1
    if action[0] == "flag":
        return (N_FUNCTIONS + action[1] * len(CLASS_NAMES)
                + CLASS_NAMES.index(action[2]))
    raise ValueError("unknown action: %r" % (action,))
