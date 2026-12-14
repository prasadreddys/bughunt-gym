"""Baseline agents and evaluation.

- RandomAgent: probes and flags at random, submits when budget is low.
- GreedyHeuristicAgent: scores each function by signature match on the
  observed features, probes the most suspicious functions, then flags
  where the probe signal (or observed signature, if unprobed) is strong.
- OracleAgent: reads ground truth, flags every planted bug, submits.
  Upper bound; not a legal policy.

Run: python3 baselines.py [episodes_per_difficulty]
"""

import random
import sys

from bug_catalogue import BUG_CLASSES, CLASS_NAMES, FEATURES
from env import BugHuntEnv
from generator import N_FUNCTIONS


class RandomAgent:
    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def act(self, obs):
        flagged = {fn for fn, _ in obs["flags"]}
        unflagged = [i for i in range(N_FUNCTIONS) if i not in flagged]
        if obs["budget_left"] <= 1 or not unflagged:
            return ("submit",)
        roll = self.rng.random()
        if roll < 0.45:
            return ("probe", self.rng.randrange(N_FUNCTIONS))
        if roll < 0.9:
            return ("flag", self.rng.choice(unflagged),
                    self.rng.choice(CLASS_NAMES))
        return ("submit",)


class GreedyHeuristicAgent:
    """Probe the most suspicious, flag on strong combined evidence."""

    FLAG_THRESHOLD = 0.75
    MAX_PROBES = 6

    def _suspicion(self, obs):
        """Best (score, class) per function from observed features."""
        out = {}
        for idx, row in enumerate(obs["features"]):
            feats = dict(zip(FEATURES, row))
            best_score, best_class = 0.0, None
            for class_name, bug in BUG_CLASSES.items():
                score = bug.signature_match(feats)
                if score > best_score:
                    best_score, best_class = score, class_name
            out[idx] = (best_score, best_class)
        return out

    def act(self, obs):
        flagged = {fn for fn, _ in obs["flags"]}
        suspicion = self._suspicion(obs)
        probed = obs["probe_signals"]

        # Combined evidence per function: probe signal wins when present.
        evidence = {}
        for idx in range(N_FUNCTIONS):
            if idx in flagged:
                continue
            if idx in probed:
                class_name = max(probed[idx], key=probed[idx].get)
                evidence[idx] = (probed[idx][class_name], class_name)
            else:
                evidence[idx] = suspicion[idx]

        # Flag only on probe-confirmed evidence: observed features are
        # noisy at higher tiers, so an observed full signature may be a
        # decoy whose protective feature was flipped in the observation.
        ready = [(s, i, c) for i, (s, c) in evidence.items()
                 if i in probed and s >= self.FLAG_THRESHOLD]
        if ready and obs["budget_left"] > 1:
            ready.sort(reverse=True)
            _, idx, class_name = ready[0]
            return ("flag", idx, class_name)

        # Otherwise probe the most suspicious unprobed function.
        unprobed = [(suspicion[i][0], i) for i in evidence if i not in probed]
        if unprobed and len(probed) < self.MAX_PROBES \
                and obs["budget_left"] > 2:
            unprobed.sort(reverse=True)
            if unprobed[0][0] >= 0.5:
                return ("probe", unprobed[0][1])

        # Probes exhausted: flag best remaining evidence if strong.
        if evidence and obs["budget_left"] > 1:
            idx = max(evidence, key=lambda i: evidence[i][0])
            if evidence[idx][0] >= 0.8:
                return ("flag", idx, evidence[idx][1])
        return ("submit",)


class OracleAgent:
    """Upper bound. Needs env ground truth; set via bind()."""

    def __init__(self):
        self.bugs = []

    def bind(self, env):
        self.bugs = list(env.contract.bugs)

    def act(self, obs):
        flagged = {fn for fn, _ in obs["flags"]}
        for fn, class_name in self.bugs:
            if fn not in flagged:
                return ("flag", fn, class_name)
        return ("submit",)


def run_agent(agent_factory, difficulty, episodes=200, seed_start=0):
    total_reward = 0.0
    tp = fp = fn_missed = 0
    for ep in range(episodes):
        env = BugHuntEnv(difficulty=difficulty)
        obs = env.reset(seed=seed_start + ep)
        agent = agent_factory(ep)
        if isinstance(agent, OracleAgent):
            agent.bind(env)
        done = False
        while not done:
            obs, reward, done, info = env.step(agent.act(obs))
            total_reward += reward
        summary = info["episode"]
        tp += summary["true_positives"]
        fp += summary["false_positives"]
        fn_missed += summary["missed"]
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn_missed) if (tp + fn_missed) else 0.0
    return {
        "mean_reward": total_reward / episodes,
        "precision": precision,
        "recall": recall,
        "tp": tp, "fp": fp, "missed": fn_missed,
    }


AGENTS = [
    ("random", lambda ep: RandomAgent(seed=1000 + ep)),
    ("greedy", lambda ep: GreedyHeuristicAgent()),
    ("oracle", lambda ep: OracleAgent()),
]


def main(episodes=200):
    print("episodes per cell: %d" % episodes)
    print("%-10s %-8s %12s %10s %10s" % ("difficulty", "agent",
                                         "mean_reward", "precision", "recall"))
    for difficulty in (1, 2, 3):
        for name, factory in AGENTS:
            r = run_agent(factory, difficulty, episodes=episodes)
            print("%-10d %-8s %12.3f %10.3f %10.3f"
                  % (difficulty, name, r["mean_reward"],
                     r["precision"], r["recall"]))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
