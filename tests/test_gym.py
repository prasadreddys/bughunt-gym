"""Tests for the bug-hunting gym core. Run from gym/:
    python3 -m unittest tests.test_gym -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bug_catalogue import BUG_CLASSES, CLASS_NAMES, FEATURES
from env import (FP_PENALTY, INVALID_PENALTY, N_ACTIONS, PROBE_COST,
                 BugHuntEnv, decode_action, encode_action)
from generator import N_FUNCTIONS, TIERS, generate


class TestGenerator(unittest.TestCase):
    def test_determinism(self):
        for difficulty in (1, 2, 3):
            a = generate(123, difficulty)
            b = generate(123, difficulty)
            self.assertEqual(a.functions, b.functions)
            self.assertEqual(a.bugs, b.bugs)

    def test_different_seeds_differ(self):
        contracts = [generate(s, 2).functions for s in range(20)]
        unique = {str(c) for c in contracts}
        self.assertGreater(len(unique), 15)

    def test_planted_bugs_match_labels(self):
        for difficulty in (1, 2, 3):
            for seed in range(100):
                contract = generate(seed, difficulty)
                for fn_idx, class_name in contract.bugs:
                    self.assertTrue(
                        BUG_CLASSES[class_name].is_present(
                            contract.functions[fn_idx]),
                        "seed %d diff %d: %s not present in fn %d"
                        % (seed, difficulty, class_name, fn_idx))

    def test_no_unlabelled_signatures(self):
        # Every full signature in true features is a labelled bug, and a
        # planted function matches only its own class.
        for difficulty in (1, 2, 3):
            for seed in range(100):
                contract = generate(seed, difficulty)
                labelled = set(contract.bugs)
                for idx, fn in enumerate(contract.functions):
                    for class_name, bug in BUG_CLASSES.items():
                        if bug.is_present(fn):
                            self.assertIn((idx, class_name), labelled)

    def test_bug_count_within_tier(self):
        for difficulty in (1, 2, 3):
            lo, hi = TIERS[difficulty]["bug_count"]
            for seed in range(100):
                n = len(generate(seed, difficulty).bugs)
                self.assertTrue(lo <= n <= hi)

    def test_feature_schema_complete(self):
        contract = generate(7, 3)
        self.assertEqual(len(contract.functions), N_FUNCTIONS)
        for fn in contract.functions:
            self.assertEqual(set(fn.keys()), set(FEATURES))


class TestEnv(unittest.TestCase):
    def test_observation_shape_stable(self):
        for difficulty in (1, 2, 3):
            env = BugHuntEnv(difficulty)
            obs = env.reset(seed=5)
            self.assertEqual(len(obs["features"]), N_FUNCTIONS)
            for row in obs["features"]:
                self.assertEqual(len(row), len(FEATURES))
            obs, _, done, _ = env.step(("probe", 0))
            self.assertEqual(len(obs["features"]), N_FUNCTIONS)
            self.assertIn(0, obs["probe_signals"])
            self.assertEqual(set(obs["probe_signals"][0].keys()),
                             set(CLASS_NAMES))

    def test_reward_accounting(self):
        env = BugHuntEnv(1)
        env.reset(seed=11)
        fn_idx, class_name = env.contract.bugs[0]
        _, reward, done, info = env.step(("flag", fn_idx, class_name))
        self.assertEqual(reward, BUG_CLASSES[class_name].severity)
        self.assertEqual(info["result"], "true_positive")
        self.assertFalse(done)

        clean = next(i for i in range(N_FUNCTIONS) if i != fn_idx)
        _, reward, _, info = env.step(("flag", clean, "reentrancy"))
        self.assertEqual(reward, -FP_PENALTY)
        self.assertEqual(info["result"], "false_positive")

        _, reward, _, _ = env.step(("probe", clean))
        self.assertEqual(reward, -PROBE_COST)

    def test_wrong_class_is_false_positive(self):
        env = BugHuntEnv(1)
        env.reset(seed=11)
        fn_idx, class_name = env.contract.bugs[0]
        wrong = next(c for c in CLASS_NAMES if c != class_name)
        _, reward, _, info = env.step(("flag", fn_idx, wrong))
        self.assertEqual(reward, -FP_PENALTY)
        self.assertEqual(info["result"], "false_positive")

    def test_duplicate_flag_penalised(self):
        env = BugHuntEnv(1)
        env.reset(seed=11)
        env.step(("flag", 0, "reentrancy"))
        _, reward, _, info = env.step(("flag", 0, "access_control"))
        self.assertEqual(reward, -INVALID_PENALTY)
        self.assertIn("invalid", info)

    def test_submit_terminates_with_summary(self):
        env = BugHuntEnv(2)
        env.reset(seed=3)
        _, _, done, info = env.step(("submit",))
        self.assertTrue(done)
        summary = info["episode"]
        self.assertEqual(summary["total_bugs"], len(env.contract.bugs))
        self.assertEqual(summary["missed"], summary["total_bugs"])
        with self.assertRaises(RuntimeError):
            env.step(("submit",))

    def test_budget_exhaustion_terminates(self):
        env = BugHuntEnv(1)
        obs = env.reset(seed=3)
        budget = obs["budget_left"]
        done = False
        for _ in range(budget):
            _, _, done, _ = env.step(("probe", 0))
        self.assertTrue(done)

    def test_clean_contract_possible_at_higher_tiers(self):
        found_clean = any(len(generate(s, 2).bugs) == 0 for s in range(50))
        self.assertTrue(found_clean)

    def test_action_encoding_round_trip(self):
        actions = [("probe", i) for i in range(N_FUNCTIONS)]
        actions += [("flag", i, c) for i in range(N_FUNCTIONS)
                    for c in CLASS_NAMES]
        actions.append(("submit",))
        self.assertEqual(len(actions), N_ACTIONS)
        for action in actions:
            self.assertEqual(decode_action(encode_action(action)), action)

    def test_invalid_inputs_raise(self):
        env = BugHuntEnv(1)
        env.reset(seed=1)
        with self.assertRaises(ValueError):
            env.step(("probe", N_FUNCTIONS))
        with self.assertRaises(ValueError):
            env.step(("flag", 0, "not_a_bug"))
        with self.assertRaises(ValueError):
            env.step(("dance",))


if __name__ == "__main__":
    unittest.main()
