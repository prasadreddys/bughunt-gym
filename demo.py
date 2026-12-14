"""Demo: measured baseline table plus a wrapper-interface smoke run.

Run: python3 demo.py [episodes]
Prints mean reward, precision and recall for random, greedy-heuristic and
oracle agents at each difficulty, then plays masked-random episodes through
the flat-vector wrapper (the interface a trainer would use).
"""

import random
import sys

from baselines import AGENTS, run_agent
from wrapper import run_episode


def masked_random_policy(rng):
    def policy(obs_vec, mask):
        legal = [i for i, ok in enumerate(mask) if ok]
        return rng.choice(legal) if legal else 0

    return policy


def main(episodes=50):
    print("episodes per cell: %d" % episodes)
    print("%-10s %-8s %12s %10s %10s" % ("difficulty", "agent", "mean_reward", "precision", "recall"))
    for difficulty in (1, 2, 3):
        for name, factory in AGENTS:
            r = run_agent(factory, difficulty, episodes=episodes)
            print("%-10d %-8s %12.3f %10.3f %10.3f" % (difficulty, name, r["mean_reward"], r["precision"], r["recall"]))

    print("\nwrapper smoke (masked random policy, flat observation):")
    for difficulty in (1, 2, 3):
        rng = random.Random(1234 + difficulty)
        totals = []
        for ep in range(10):
            total, summary = run_episode(masked_random_policy(rng), difficulty=difficulty, seed=ep)
            totals.append(total)
        print("difficulty %d: mean total reward %+.2f over 10 episodes" % (difficulty, sum(totals) / len(totals)))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 50)
