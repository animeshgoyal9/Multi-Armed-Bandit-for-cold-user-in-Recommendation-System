import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from mab_cold_user.bandits import EpsilonGreedy, ThompsonSampling, UCB1
from mab_cold_user.simulate import run_episode


class TestBanditBugFixes(unittest.TestCase):
    def test_epsilon_greedy_updates_the_arm_that_was_pulled(self):
        # v1 updated the newly picked arm with the previous reward.
        policy = EpsilonGreedy(3, np.random.default_rng(0), epsilon=0.0)
        arm = policy.select_arm()
        policy.update(arm, 1.0)
        self.assertEqual(policy.counts[arm], 1)
        self.assertEqual(policy.mean_reward[arm], 1.0)
        self.assertEqual(policy.counts.sum(), 1)

    def test_first_call_does_not_crash(self):
        # v1 crashed on last_reward=None on the first pull.
        for cls in (EpsilonGreedy, ThompsonSampling, UCB1):
            policy = cls(4, np.random.default_rng(1))
            arm = policy.select_arm()
            policy.update(arm, 0.8)

    def test_thompson_reward_scale_is_consistent(self):
        # Reward 1.0 must add 1 to alpha and 0 to beta (not 5 - 1 = 4).
        policy = ThompsonSampling(2, np.random.default_rng(0))
        policy.update(0, 1.0)
        self.assertEqual(policy.alpha[0], 2.0)
        self.assertEqual(policy.beta[0], 1.0)
        policy.update(1, 0.0)
        self.assertEqual(policy.alpha[1], 1.0)
        self.assertEqual(policy.beta[1], 2.0)

    def test_ucb_tracks_per_arm_means(self):
        policy = UCB1(3, np.random.default_rng(0))
        for arm, reward in [(0, 0.2), (1, 0.9), (2, 0.5)]:
            policy.update(arm, reward)
        np.testing.assert_allclose(policy.mean_reward, [0.2, 0.9, 0.5])
        # Best mean, equal counts -> UCB must pick arm 1.
        self.assertEqual(policy.select_arm(), 1)

    def test_reward_out_of_range_rejected(self):
        policy = ThompsonSampling(2, np.random.default_rng(0))
        with self.assertRaises(ValueError):
            policy.update(0, 4.5)  # raw 0-5 rating must be normalised first

    def test_no_movie_recommended_twice(self):
        # v1 had the removal line commented out, so argmax repeated itself.
        scores = np.array([[5.0, 4.0, 3.0, 2.0, 1.0]])
        cols = np.arange(5)
        rewards = np.array([1.0, 0.8, 0.6, 0.4, 0.2])
        policy = ThompsonSampling(1, np.random.default_rng(0))
        curve = run_episode(policy, scores, cols, rewards, horizon=5)
        np.testing.assert_allclose(curve, rewards)  # each movie exactly once

    def test_thompson_learns_better_arm(self):
        rng = np.random.default_rng(7)
        policy = ThompsonSampling(2, rng)
        true_means = [0.3, 0.8]
        picks = []
        for _ in range(300):
            arm = policy.select_arm()
            picks.append(arm)
            policy.update(arm, float(rng.random() < true_means[arm]))
        self.assertGreater(np.mean(picks[-100:]), 0.9)


if __name__ == "__main__":
    unittest.main()
