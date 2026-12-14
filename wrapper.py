"""Submission wrapper for the smart-contract bug-hunting gym.

Wraps BugHuntEnv (env.py) in the Gymnasium-style interface most RL
gym formats expect, without depending on gymnasium being installed:

    env = make_env(difficulty=2)
    obs, info = env.reset(seed=42)
    obs, reward, terminated, truncated, info = env.step(action_code)

- Action space: Discrete(N_ACTIONS) integer codes (see env.decode_action):
  [0, 8) probes, [8, 72) flags, 72 submit. env.action_mask() marks
  codes that are currently pointless (flagging an already-flagged
  function, probing a flagged function) so trainers can mask them.
- Observation: one flat float vector, fixed length OBS_DIM, laid out as
    features      8 fns x 16 features (counts clipped to [0, 1] via /5)
    probe_signals 8 fns x 8 classes (0.0 when not probed)
    probed_mask   8 (1.0 once a function has been probed)
    flagged_mask  8 (1.0 once a function has been flagged)
    budget_frac   budget_left / tier budget
    difficulty    tier / 3
  The raw dict observation stays available via env.raw_observation()
  for formats that prefer structured observations.
- terminated=True when the agent submits or the budget runs out
  (the episode's natural end); truncated is always False because the
  budget is part of the task, not an external time limit.

Format unknowns that still wait on the HackerRank shortlist email are
listed in SUBMISSION-CHECKLIST.md. Everything format-independent is
done here: if the email asks for a different entry point, only this
file's surface changes, not the gym.
"""

from bug_catalogue import CLASS_NAMES, FEATURES
from env import N_ACTIONS, BugHuntEnv, decode_action
from generator import N_FUNCTIONS, TIERS

_COUNT_FEATURES = {"external_calls", "state_writes_total"}
_COUNT_SCALE = 5.0

OBS_DIM = (
    N_FUNCTIONS * len(FEATURES)      # features
    + N_FUNCTIONS * len(CLASS_NAMES)  # probe signals
    + N_FUNCTIONS                     # probed mask
    + N_FUNCTIONS                     # flagged mask
    + 2                               # budget fraction, difficulty
)


def flatten_observation(obs):
    """Dict observation -> flat float vector of length OBS_DIM."""
    vec = []
    for row in obs["features"]:
        for feat, value in zip(FEATURES, row):
            if feat in _COUNT_FEATURES:
                vec.append(min(1.0, max(0.0, value / _COUNT_SCALE)))
            else:
                vec.append(float(value))
    signals = obs["probe_signals"]
    for fn in range(N_FUNCTIONS):
        per_class = signals.get(fn, {})
        for class_name in CLASS_NAMES:
            vec.append(float(per_class.get(class_name, 0.0)))
    for fn in range(N_FUNCTIONS):
        vec.append(1.0 if fn in signals else 0.0)
    flagged = {fn for fn, _ in obs["flags"]}
    for fn in range(N_FUNCTIONS):
        vec.append(1.0 if fn in flagged else 0.0)
    budget_total = TIERS[obs["difficulty"]]["budget"]
    vec.append(obs["budget_left"] / budget_total)
    vec.append(obs["difficulty"] / 3.0)
    assert len(vec) == OBS_DIM
    return vec


class BugHuntGym:
    """Gymnasium-style adapter over BugHuntEnv."""

    metadata = {"render_modes": []}

    def __init__(self, difficulty=2):
        self._env = BugHuntEnv(difficulty=difficulty)
        self.difficulty = difficulty
        self.action_space_n = N_ACTIONS
        self.observation_dim = OBS_DIM
        self._last_obs = None

    def reset(self, seed=None, options=None):
        obs = self._env.reset(seed=seed)
        self._last_obs = obs
        return flatten_observation(obs), {"difficulty": self.difficulty}

    def step(self, action_code):
        action = decode_action(int(action_code))
        obs, reward, done, info = self._env.step(action)
        self._last_obs = obs
        return flatten_observation(obs), float(reward), bool(done), False, info

    def action_mask(self):
        """1 for codes worth taking now, 0 for pointless ones.

        Flagging or probing an already-flagged function can never
        help (a second flag costs INVALID_PENALTY, a probe buys a
        signal that can no longer be acted on), so those codes are
        masked out. Submit is always available.
        """
        mask = [1] * N_ACTIONS
        if self._last_obs is None:
            return mask
        flagged = {fn for fn, _ in self._last_obs["flags"]}
        for fn in flagged:
            mask[fn] = 0  # probe
            for c in range(len(CLASS_NAMES)):
                mask[N_FUNCTIONS + fn * len(CLASS_NAMES) + c] = 0  # flags
        return mask

    def raw_observation(self):
        return self._last_obs

    def close(self):
        pass


def make_env(difficulty=2):
    return BugHuntGym(difficulty=difficulty)


def run_episode(policy, difficulty=2, seed=0):
    """Run one episode with policy(obs_vec, mask) -> action_code.

    Returns (total_reward, episode_summary). Smoke-test helper for
    trainers and for the validity checks in SUBMISSION-CHECKLIST.md.
    """
    env = make_env(difficulty)
    obs, _ = env.reset(seed=seed)
    total = 0.0
    while True:
        obs, reward, terminated, truncated, info = env.step(
            policy(obs, env.action_mask()))
        total += reward
        if terminated or truncated:
            return total, info.get("episode", {})
