"""Bandit policies with one shared interface.

Every policy implements:
    arm = policy.select_arm()
    policy.update(arm, reward)   # reward in [0, 1]

This fixes three v1 bugs:
- epsilon-greedy updated the newly picked arm with the *previous* reward
  (off-by-one) and crashed on the first call with last_reward=None;
- Thompson sampling mixed reward scales (alpha += reward with reward
  normalised to [0, 1] but beta += 5 - reward, assuming 0-5 ratings);
- UCB kept a scalar mean/delta instead of per-arm arrays and returned an
  arm index while the other policies returned a movie id.
"""
from __future__ import annotations

import numpy as np


def _check_reward(reward: float) -> float:
    r = float(reward)
    if not 0.0 <= r <= 1.0:
        raise ValueError(f"reward must be in [0, 1], got {r}")
    return r


class BanditPolicy:
    name = "base"

    def __init__(self, n_arms: int, rng: np.random.Generator):
        if n_arms < 1:
            raise ValueError("n_arms must be >= 1")
        self.n_arms = n_arms
        self.rng = rng
        self.counts = np.zeros(n_arms, dtype=int)
        self.mean_reward = np.zeros(n_arms, dtype=float)
        self.t = 0

    def select_arm(self) -> int:  # pragma: no cover - abstract
        raise NotImplementedError

    def update(self, arm: int, reward: float) -> None:
        r = _check_reward(reward)
        self.counts[arm] += 1
        self.t += 1
        # Incremental mean for exactly the arm that produced this reward.
        self.mean_reward[arm] += (r - self.mean_reward[arm]) / self.counts[arm]


class RandomPolicy(BanditPolicy):
    name = "random"

    def select_arm(self) -> int:
        return int(self.rng.integers(self.n_arms))


class EpsilonGreedy(BanditPolicy):
    name = "epsilon_greedy"

    def __init__(self, n_arms, rng, epsilon: float = 0.1):
        super().__init__(n_arms, rng)
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        self.epsilon = epsilon

    def select_arm(self) -> int:
        # Explore uniformly at random; otherwise exploit the best mean so far.
        # Unpulled arms have mean 0, so force one pull of each arm first --
        # otherwise greedy can lock onto the first arm forever.
        unpulled = np.flatnonzero(self.counts == 0)
        if len(unpulled):
            return int(unpulled[0])
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_arms))
        return int(np.argmax(self.mean_reward))


class ThompsonSampling(BanditPolicy):
    """Beta-Bernoulli Thompson sampling for rewards in [0, 1].

    A fractional reward r is treated as r of a success and (1 - r) of a
    failure, on one consistent scale.
    """

    name = "thompson"

    def __init__(self, n_arms, rng, prior_alpha: float = 1.0, prior_beta: float = 1.0):
        super().__init__(n_arms, rng)
        self.alpha = np.full(n_arms, float(prior_alpha))
        self.beta = np.full(n_arms, float(prior_beta))

    def select_arm(self) -> int:
        theta = self.rng.beta(self.alpha, self.beta)
        return int(np.argmax(theta))

    def update(self, arm: int, reward: float) -> None:
        r = _check_reward(reward)
        super().update(arm, r)
        self.alpha[arm] += r
        self.beta[arm] += 1.0 - r


class UCB1(BanditPolicy):
    name = "ucb1"

    def __init__(self, n_arms, rng, c: float = 1.0):
        super().__init__(n_arms, rng)
        self.c = float(c)

    def select_arm(self) -> int:
        unpulled = np.flatnonzero(self.counts == 0)
        if len(unpulled):
            return int(unpulled[0])
        # Per-arm bonus for every arm (v1 only updated the last-picked arm).
        bonus = self.c * np.sqrt(np.log(self.t) / self.counts)
        return int(np.argmax(self.mean_reward + bonus))


POLICIES = {
    "random": RandomPolicy,
    "epsilon_greedy": EpsilonGreedy,
    "thompson": ThompsonSampling,
    "ucb1": UCB1,
}
