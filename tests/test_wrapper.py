"""Wrapper tests: shapes, masking, determinism, learnability sanity."""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from env import N_ACTIONS, encode_action  # noqa: E402
from wrapper import OBS_DIM, flatten_observation, make_env, run_episode  # noqa: E402


class TestWrapper(unittest.TestCase):
    def test_reset_step_shapes(self):
        env = make_env(2)
        obs, info = env.reset(seed=7)
        self.assertEqual(len(obs), OBS_DIM)
        self.assertTrue(all(isinstance(x, float) for x in obs))
        obs, reward, terminated, truncated, info = env.step(0)  # probe fn 0
        self.assertEqual(len(obs), OBS_DIM)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertIn("probe_signal", info)

    def test_flatten_matches_dim_all_tiers(self):
        for tier in (1, 2, 3):
            env = make_env(tier)
            obs, _ = env.reset(seed=3)
            self.assertEqual(len(obs), OBS_DIM)
            self.assertEqual(len(flatten_observation(env.raw_observation())),
                             OBS_DIM)

    def test_mask_blocks_flagged_function(self):
        env = make_env(1)
        env.reset(seed=11)
        env.step(encode_action(("flag", 2, "reentrancy")))
        mask = env.action_mask()
        self.assertEqual(mask[2], 0)  # probe fn 2 masked
        flag_codes = [encode_action(("flag", 2, c)) for c in
                      ("reentrancy", "zero_address", "frontrunning")]
        self.assertTrue(all(mask[c] == 0 for c in flag_codes))
        self.assertEqual(mask[N_ACTIONS - 1], 1)  # submit always open
        self.assertEqual(mask[0], 1)  # other functions untouched

    def test_same_seed_same_episode(self):
        def play(seed):
            env = make_env(3)
            obs, _ = env.reset(seed=seed)
            rewards = []
            for code in (0, 1, encode_action(("flag", 0, "reentrancy")),
                         N_ACTIONS - 1):
                obs, r, term, trunc, info = env.step(code)
                rewards.append(r)
            return obs, rewards

        obs_a, rewards_a = play(99)
        obs_b, rewards_b = play(99)
        self.assertEqual(rewards_a, rewards_b)
        self.assertEqual(obs_a, obs_b)

    def test_episode_terminates_on_budget(self):
        def always_probe(obs, mask):
            return 0

        total, summary = run_episode(always_probe, difficulty=1, seed=5)
        self.assertIn("total_bugs", summary)
        self.assertLess(total, 0)  # 16 probes x -0.25, no flags

    def test_probe_then_flag_beats_random(self):
        # A simple heuristic: probe every function, flag the strongest
        # signal above 0.75. Must beat a random masked policy on mean
        # reward across seeds, or the gym teaches nothing.
        def heuristic(obs, mask):
            # obs layout: 128 features, 64 signals, 8 probed, 8 flagged
            signals = obs[128:192]
            probed = obs[192:200]
            flagged = obs[200:208]
            for fn in range(8):
                if not probed[fn] and not flagged[fn]:
                    return fn  # probe
            best_fn, best_class, best_score = None, None, 0.9
            for fn in range(8):
                if flagged[fn]:
                    continue
                for c in range(8):
                    score = signals[fn * 8 + c]
                    if score > best_score:
                        best_fn, best_class, best_score = fn, c, score
            if best_fn is None:
                return N_ACTIONS - 1  # submit
            return 8 + best_fn * 8 + best_class

        def random_policy_factory(seed):
            rng = random.Random(seed)

            def policy(obs, mask):
                legal = [i for i, m in enumerate(mask) if m]
                return rng.choice(legal)

            return policy

        heur = [run_episode(heuristic, 2, s)[0] for s in range(40)]
        rand = [run_episode(random_policy_factory(s), 2, s)[0]
                for s in range(40)]
        self.assertGreater(sum(heur) / len(heur), sum(rand) / len(rand))

    def test_calibration_positive_at_all_tiers(self):
        # Reward calibration lock (measured 13 Dec 2026, 200 seeds):
        # probe-all + flag-above-0.9 earns +4.69 / +2.69 / +1.35 at
        # tiers 1/2/3, while flag-everything earns about -30 and
        # random about -28. Skilled play must stay positive and
        # gaming must stay negative at every tier.
        def heuristic(obs, mask):
            signals = obs[128:192]
            probed = obs[192:200]
            flagged = obs[200:208]
            for fn in range(8):
                if not probed[fn] and not flagged[fn]:
                    return fn
            best_fn, best_class, best_score = None, None, 0.9
            for fn in range(8):
                if flagged[fn]:
                    continue
                for c in range(8):
                    score = signals[fn * 8 + c]
                    if score > best_score:
                        best_fn, best_class, best_score = fn, c, score
            if best_fn is None:
                return N_ACTIONS - 1
            return 8 + best_fn * 8 + best_class

        def flag_all(obs, mask):
            flagged = obs[200:208]
            for fn in range(8):
                if not flagged[fn]:
                    return 8 + fn * 8
            return N_ACTIONS - 1

        for tier in (1, 2, 3):
            heur = [run_episode(heuristic, tier, s)[0] for s in range(200)]
            spam = [run_episode(flag_all, tier, s)[0] for s in range(200)]
            self.assertGreater(sum(heur) / len(heur), 0,
                               "tier %d heuristic not positive" % tier)
            self.assertLess(sum(spam) / len(spam), -20,
                            "tier %d flag-all not punished" % tier)


if __name__ == "__main__":
    unittest.main()
